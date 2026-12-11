"""Download the full text of every entry in proposal/references.bib into proposal/papers/.

Run from the repo root:  uv run python scripts/fetch_papers.py
Existing files are skipped, so re-running only fetches what is missing.
Uses only the standard library.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "proposal" / "papers"

ARXIV = "https://arxiv.org/pdf/{}"
ACL = "https://aclanthology.org/{}.pdf"

# bib key -> (file stem, list of candidate URLs tried in order)
PAPERS: dict[str, tuple[str, list[str]]] = {
    # Cited in proposal.tex
    "gao2023scaling": (
        "gao2023scaling",
        ["https://proceedings.mlr.press/v202/gao23h/gao23h.pdf", ARXIV.format("2210.10760")],
    ),
    "laban-etal-2021-keep": ("laban-etal-2021-keep", [ACL.format("2021.acl-long.498")]),
    "sokova-etal-2025-squrel": ("sokova-etal-2025-squrel", [ACL.format("2025.tsar-1.21")]),
    "tanprasert-kauchak-2021-flesch": (
        "tanprasert-kauchak-2021-flesch",
        [ACL.format("2021.gem-1.1")],
    ),
    "liu2026sociohack": ("liu2026sociohack", [ARXIV.format("2606.04075")]),
    "chen2026factuality": ("chen2026factuality", [ARXIV.format("2508.05618")]),
    "fein-etal-2026-litbench": ("fein-etal-2026-litbench", [ACL.format("2026.eacl-long.362")]),
    "qwen3": ("qwen3", [ARXIV.format("2505.09388")]),
    # Notes only
    "rafailov2024scaling": ("rafailov2024scaling", [ARXIV.format("2406.02900")]),
    "khalaf2025inference": ("khalaf2025inference", [ARXIV.format("2506.19248")]),
    "alva-manchego-etal-2025-findings": (
        "alva-manchego-etal-2025-findings",
        [ACL.format("2025.tsar-1.8")],
    ),
    "zha-etal-2023-alignscore": ("zha-etal-2023-alignscore", [ACL.format("2023.acl-long.634")]),
    "shao2024deepseekmath": ("shao2024deepseekmath", [ARXIV.format("2402.03300")]),
    "pan2022effects": ("pan2022effects", [ARXIV.format("2201.03544")]),
    "mahmoud2026rubric": ("mahmoud2026rubric", [ARXIV.format("2605.12474")]),
    "xie2026impossiblerubrics": ("xie2026impossiblerubrics", [ARXIV.format("2609.16816")]),
    "wang2026rewardhackingsurvey": ("wang2026rewardhackingsurvey", [ARXIV.format("2604.13602")]),
    "roit-etal-2023-factually": ("roit-etal-2023-factually", [ACL.format("2023.acl-long.344")]),
    "ribeiro-etal-2023-generating": (
        "ribeiro-etal-2023-generating",
        [ACL.format("2023.emnlp-main.714")],
    ),
    "claro2026": (
        "claro2026-LESSONS",
        [
            "https://raw.githubusercontent.com/dothereading/claro/main/LESSONS.md",
            "https://raw.githubusercontent.com/dothereading/claro/master/LESSONS.md",
        ],
    ),
    "aggarwal2025l1": ("aggarwal2025l1", [ARXIV.format("2503.04697")]),
    "jeong2026right": ("jeong2026right", [ARXIV.format("2604.05302")]),
    "hubarava2026cats": ("hubarava2026cats", [ARXIV.format("2604.01779")]),
    "sepehri2023passivepy": (
        "sepehri2023passivepy_preprint",
        ["https://osf.io/download/zc7qg/"],
    ),  # PsyArXiv preprint (Wiley version is paywalled)
    "alva-manchego-etal-2020-asset": (
        "alva-manchego-etal-2020-asset",
        [ACL.format("2020.acl-main.424")],
    ),
    "raheja2023coedit": ("raheja2023coedit", [ARXIV.format("2305.09857")]),
    "tran-etal-2025-readctrl": ("tran-etal-2025-readctrl", [ACL.format("2025.in2writing-1.3")]),
    "zheng2025gspo": ("zheng2025gspo", [ARXIV.format("2507.18071")]),
    "vajjala2025onenrc": ("vajjala2025onenrc", [ACL.format("2025.tsar-1.9")]),
    "ayguade2026catalan": ("ayguade2026catalan", [ARXIV.format("2609.04823")]),
    # Cited in progress-update.tex
    "sutton2019bitter": (
        "sutton2019bitter",
        ["http://www.incompleteideas.net/IncIdeas/BitterLesson.html"],
    ),
    "sheng2025hybridflow": ("sheng2025hybridflow", [ARXIV.format("2409.19256")]),
    # Not in references.bib
    "moskovitz2023": (
        "moskovitz2023-constrained-rlhf_arXiv-2310.04373v2",
        [ARXIV.format("2310.04373v2")],
    ),
}

UA = "Mozilla/5.0 (paper-fetch script; academic use)"


def fetch(url: str) -> bytes:
    """Download ``url`` with a polite User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        data: bytes = r.read()
    return data


def main() -> int:
    """Fetch every missing paper; return 1 if any is still missing."""
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    for key, (stem, urls) in PAPERS.items():
        ext = Path(urls[0]).suffix if urls[0].endswith((".md", ".html")) else ".pdf"
        dest = OUT / f"{stem}{ext}"
        if dest.exists():
            print(f"skip  {key}")
            continue
        for url in urls:
            try:
                data = fetch(url)
            # any failure, network or parse, moves on to the next mirror
            except Exception as e:  # noqa: BLE001  # pylint: disable=broad-exception-caught
                print(f"  ..  {key}: {url} -> {e}")
                continue
            if ext == ".pdf" and not data.startswith(b"%PDF"):
                print(f"  ..  {key}: {url} -> not a PDF")
                continue
            dest.write_bytes(data)
            print(f"ok    {key}  ({len(data) // 1024} KB)  {url}")
            break
        else:
            failed.append(key)
            print(f"FAIL  {key}")
        time.sleep(1)  # be polite to arXiv / ACL Anthology
    print(f"\n{len(PAPERS) - len(failed)}/{len(PAPERS)} present; missing: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
