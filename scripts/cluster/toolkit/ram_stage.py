"""Keep a read-only checkpoint copy in Linux memfds, without disk weight copies."""

import argparse
import ctypes
import importlib
import json
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import BinaryIO


def copy_to_ram(source: BinaryIO, target: BinaryIO) -> int:
    """Copy without reading the destination back or calculating a digest."""
    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    target.flush()
    return target.tell()


def capacity(required: int) -> None:
    """Leave 64 GiB headroom within the container memory allowance."""
    limit = Path("/sys/fs/cgroup/memory.max").read_text(encoding="ascii").strip()
    used = int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="ascii"))
    if limit != "max" and used + required + 64 * 1024**3 > int(limit):
        raise MemoryError("Checkpoint plus 64 GiB headroom exceeds memory limit")


def ram_file(name: str) -> BinaryIO:
    """Return a RAM file whose lifetime is held by this process."""
    library = ctypes.CDLL(None, use_errno=True)
    create = library.memfd_create
    create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    create.restype = ctypes.c_int
    descriptor = int(create(name.encode(), 2))
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return os.fdopen(descriptor, "w+b")


def seal(handle: BinaryIO) -> None:
    """Prevent subsequent writes, resizing, or weakening of the file seals."""
    control = importlib.import_module("fcntl")
    control.fcntl(
        handle.fileno(),
        getattr(control, "F_ADD_SEALS", 1033),
        15,  # Linux fcntl.h: WRITE | GROW | SHRINK | SEAL, verified on target.
    )


def probe(destination: Path) -> None:
    """Check ordinary reads and safetensors mmap through the proposed paths."""
    header = json.dumps(
        {"x": {"dtype": "I64", "shape": [1], "data_offsets": [0, 8]}}
    ).encode()
    header += b" " * (-len(header) % 8)
    payload = struct.pack("<Q", len(header)) + header + struct.pack("<q", 42)
    with ram_file("ram-stage-probe") as handle:
        handle.write(payload)
        handle.flush()
        link = destination / "probe.safetensors"
        link.symlink_to(f"/proc/{os.getpid()}/fd/{handle.fileno()}")
        if link.read_bytes() != payload:
            raise ValueError("Cross-path read mismatch")
        seal(handle)
        subprocess.run(
            ["cmp", "--", str(link), f"/proc/self/fd/{handle.fileno()}"],
            pass_fds=(handle.fileno(),),
            check=True,
        )
        tensors = importlib.import_module("safetensors")
        with tensors.safe_open(str(link), framework="pt", device="cpu") as model:
            if model.get_tensor("x").item() != 42:
                raise ValueError("Safetensors RAM mapping mismatch")
    print("PROBE PASSED: RAM path and safetensors mmap", flush=True)


def model_files(source: Path, recursive: bool = False) -> list[Path]:
    """List source files, optionally preserving a nested model partition."""
    paths = source.rglob("*") if recursive else source.iterdir()
    return sorted(path for path in paths if path.is_file())


def stage(source: Path, destination: Path, recursive: bool = False) -> None:
    """Populate RAM files and retain their descriptors."""
    files = model_files(source, recursive)
    if not files:
        raise ValueError("Source contains no files")
    capacity(sum(path.stat().st_size for path in files))
    handles: list[BinaryIO] = []
    manifest: list[dict[str, str | int]] = []
    started = time.monotonic()
    for path in files:
        relative = path.relative_to(source)
        handle = ram_file(path.name)
        handles.append(handle)
        with path.open("rb") as original:
            size = copy_to_ram(original, handle)
        seal(handle)
        link = destination / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(f"/proc/{os.getpid()}/fd/{handle.fileno()}")
        manifest.append({"name": relative.as_posix(), "bytes": size})
        print(f"STAGED {relative.as_posix()} {size} bytes", flush=True)
    record = {
        "pid": os.getpid(),
        "seconds": time.monotonic() - started,
        "model_file_verification": "disabled",
        "files": manifest,
    }
    with (destination / "RAM_STAGE_READY.json").open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2)
    print(f"READY {destination} keeper_pid={os.getpid()}", flush=True)
    # No file cleanup: stopping the keeper releases RAM, leaving inspected links.
    while True:
        time.sleep(3600)


def main() -> None:
    """Require a fresh personal destination and explicit source or tiny probe."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()
    destination = args.destination.resolve()
    if not destination.is_relative_to("/root") or destination == Path("/root"):
        raise ValueError("Destination must be a fresh directory under /root")
    if not args.probe and args.source is None:
        raise ValueError("--source is required for staging")
    destination.mkdir(exist_ok=False)
    if args.probe:
        probe(destination)
    else:
        stage(args.source, destination, args.recursive)


if __name__ == "__main__":
    main()
