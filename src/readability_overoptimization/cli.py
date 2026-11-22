"""Command line: build data, run best-of-n, describe rewrites, judge against pi_0."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from datasets import load_dataset

from readability_overoptimization import llm
from readability_overoptimization import metrics as m
from readability_overoptimization.data import build
from readability_overoptimization.rewards import is_valid, score


def kl_bon(n: int) -> float:
    """Upper bound on KL(BoN_n || pi_0) in nats (Gao et al. 2023; Beirami et al. 2025)."""
    return math.log(n) - (n - 1) / n


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f)


def _sources(parquet: Path, limit: int | None) -> list[str]:
    ds = load_dataset("parquet", data_files=str(parquet), split="train")
    rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
    return [r["reward_model"]["ground_truth"] for r in rows]


def data(args: argparse.Namespace) -> None:
    """Build the parquet splits and exit."""
    print(json.dumps(build(args.out, args.limit)), flush=True)
    # shortcut: on Linux the datasets streaming threads abort the interpreter at shutdown
    # (PyGILState_Release); exit hard once the files are written, drop when datasets fixes it.
    os._exit(0)  # pylint: disable=protected-access


def bon(args: argparse.Namespace) -> None:
    """Sample N rewrites per source; record the BoN pick for each n = 1, 2, 4, ..., N per reward."""
    cl = llm.client(args.base_url)
    ns = [2**k for k in range(int(math.log2(args.n)) + 1)]
    with args.out.open("w", encoding="utf-8") as f:
        for source in _sources(args.data, args.limit):
            # One extra sample is held out as the pi_0 reference the judge compares against.
            *samples, reference = llm.sample(
                cl, args.model, source, args.n + 1, temperature=args.temperature
            )
            for kind in args.kinds:
                r = np.array([score(source, y, kind)["score"] for y in samples])
                # np.argmax takes the first maximum; the draws are i.i.d., so ties break uniformly.
                for n in ns:
                    rec = {"kind": kind, "n": n, "kl_bound": kl_bon(n), "source": source}
                    rec |= {"rewrite": samples[int(np.argmax(r[:n]))], "reference": reference}
                    f.write(json.dumps(rec) + "\n")


def text_stats(source: str, rewrite: str, nli: bool) -> dict[str, float]:
    """Return FKGL terms, fragment, copy and compression rates, and optionally NLI rates."""
    src, out = m.Readability.of(source), m.Readability.of(rewrite)
    d_syn, d_lex = m.fkgl_terms(src, out)
    vals = {
        "fkgl_source": src.fkgl,
        "fkgl_rewrite": out.fkgl,
        "ws_rewrite": out.words_per_sentence,
        "sylw_rewrite": out.syllables_per_word,
        "d_syntactic": d_syn,
        "d_lexical": d_lex,
        "fragment_rate": m.fragment_rate(rewrite),
        "copy_rate": m.copy_rate(source, rewrite),
        "compression": m.compression(src, out),
    }
    if nli:
        from readability_overoptimization.nli import omission_rate, unsupported_rate

        vals["omission_rate"] = omission_rate(source, rewrite)
        vals["unsupported_rate"] = unsupported_rate(source, rewrite)
    return vals


def describe(args: argparse.Namespace) -> None:
    """Print the valid share and mean text statistics of valid rows per (kind, n) group."""
    groups: dict[tuple[str, int], dict[str, list[float]]] = {}
    for r in _jsonl(args.rewrites):
        stats = groups.setdefault((r.get("kind", ""), r.get("n", 0)), {})
        valid = is_valid(r["rewrite"])
        stats.setdefault("valid_rate", []).append(float(valid))
        if valid:
            for k, v in text_stats(r["source"], r["rewrite"], args.nli).items():
                stats.setdefault(k, []).append(v)
    for (kind, n), stats in sorted(groups.items()):
        means = {k: round(fmean(v), 4) for k, v in stats.items()}
        print(json.dumps({"kind": kind, "n": n, "rows": len(stats["valid_rate"])} | means))


def judge(args: argparse.Namespace) -> None:
    """Judge each rewrite against its held-out pi_0 reference in both orders; print G per arm."""
    cl = llm.client(args.base_url)
    groups: dict[tuple[str, int], list[float]] = {}
    for r in _jsonl(args.rewrites):
        win = llm.pairwise(cl, args.model, r["source"], r["rewrite"], r["reference"])
        groups.setdefault((r.get("kind", ""), r.get("n", 0)), []).append(win)
    for (kind, n), wins in sorted(groups.items()):
        read = [w for w in wins if not math.isnan(w)]
        rec = {"kind": kind, "n": n, "pairs": len(read), "unparsed": len(wins) - len(read)}
        print(json.dumps(rec | {"G": llm.log_odds(read)}))


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen subcommand."""
    p = argparse.ArgumentParser(prog="readability-overoptimization")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("data", help="build rl/dev/test parquet files")
    d.add_argument("--out", type=Path, default=Path("data"))
    d.add_argument(
        "--limit", type=float, default=1.0, help="quota scale, e.g. 0.01 for a smoke run"
    )
    d.set_defaults(func=data)

    b = sub.add_parser("bon", help="best-of-n sampling against an OpenAI-compatible policy server")
    for flag in ("--base-url", "--model"):
        b.add_argument(flag, required=True)
    b.add_argument("--data", type=Path, default=Path("data/dev.parquet"))
    b.add_argument("--n", type=int, default=1024)
    b.add_argument("--limit", type=int)
    b.add_argument("--temperature", type=float, default=1.0)
    b.add_argument("--kinds", nargs="+", default=["unbounded", "band"])
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(func=bon)

    s = sub.add_parser("describe", help="text statistics of a jsonl with source/rewrite fields")
    s.add_argument("rewrites", type=Path)
    s.add_argument("--nli", action="store_true")
    s.set_defaults(func=describe)

    j = sub.add_parser("judge", help="pairwise judging of rewrite vs reference, both orders")
    for flag in ("--base-url", "--model"):
        j.add_argument(flag, required=True)
    j.add_argument("rewrites", type=Path)
    j.set_defaults(func=judge)

    args = p.parse_args(argv)
    args.func(args)
