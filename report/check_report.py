"""Regression checks for the course report: the author's requirements stay fixed after edits.

Run from the repo root after a LaTeX build (``latexmk -pdf main`` in ``report/``)::

    uv run python report/check_report.py [--pdf report/main.pdf --tex report/main.tex]
    uv run python report/check_report.py --warn error   # soft checks fail the run too
    uv run python report/check_report.py --warn hide    # print hard checks and INFO only

Each check prints PASS, FAIL, WARN or INFO with the page (``p.N``) or source line (``l.N``) and the
evidence. Hard checks print FAIL and set exit code 1. Soft checks print WARN, which does not change
the exit code unless ``--warn error`` is given. INFO lines (such as the PENDING count) never fail.

The checks come from the author's requirement list (2026-12-11), the checkable rules in the design
research notes (section B) and the measured checks of build v3. The checks live in
``checks_layout.py`` and ``checks_text.py``; the limits and the lists the author is expected to
extend (``JARGON``, ``MODEL_NAMES``, ``LINKED_NAMES``, ``ALLOWED_DASH_NAMES``, ``PROSE_TABLES``,
``PRIVATE_PATTERNS``) are at the top of ``checklib.py``.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import Counter
from pathlib import Path

import checks_layout
import checks_text
from checklib import CHECKS, Ctx, Result

CHECK_MODULES = (checks_layout, checks_text)  # importing them registers their checks


# --------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------


def run_checks(ctx: Ctx, warn: str) -> int:
    """Run every check, print the results, and return the exit code."""
    counts: Counter[str] = Counter()
    for chk in CHECKS:
        try:
            results = chk.func(ctx)
        except Exception as exc:  # noqa: BLE001  # pylint: disable=broad-exception-caught
            # A crashing check is reported as a failure instead of stopping the run.
            results = [Result("FAIL", chk.func.__name__, "", f"check crashed: {exc!r}")]
        for r in results:
            if chk.soft and r.status == "FAIL":
                r.status = "WARN"
            if r.status == "WARN" and warn == "error":
                r.status = "FAIL"
            counts[r.status] += 1
            if r.status == "WARN" and warn == "hide":
                continue
            where = f" {r.where}" if r.where else ""
            print(f"{r.status:4} {r.check}{where}: {r.evidence}")
    print(f"\nSummary: {dict(counts)}")
    return 1 if counts["FAIL"] else 0


def main() -> int:
    """Parse arguments and run the checks."""
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--pdf", type=Path, default=here / "main.pdf")
    ap.add_argument("--tex", type=Path, default=here / "main.tex")
    ap.add_argument(
        "--warn",
        choices=["show", "hide", "error"],
        default="show",
        help="soft checks: show as WARN (default), hide, or treat as errors",
    )
    args = ap.parse_args()
    if isinstance(sys.stdout, io.TextIOWrapper):  # typed as TextIO, which has no reconfigure
        sys.stdout.reconfigure(encoding="utf-8")
    ctx = Ctx(args.pdf, args.tex)
    ctx.load()
    return run_checks(ctx, args.warn)


if __name__ == "__main__":
    sys.exit(main())
