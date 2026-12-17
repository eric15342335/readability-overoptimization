# mypy: disallow-untyped-calls=False
"""Render the report figures and the report's first page for the docs.

Run from anywhere:  uv run poe images   (or  uv run python scripts/docs_images.py)
Reads report/figures/fig*.pdf and report/main.pdf. Writes docs/assets/<stem>.png and
docs/assets/report-page1.png. Rerun after the figures or the report change. The README hero and
the social preview come from scripts/docs_hero.py.

It also compiles the README example card (docs/assets/example-light.png and example-dark.png)
from LaTeX, so it needs latexmk and pdfLaTeX; see write_example_card.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"
FIGURE_DPI = 200
PAGE_DPI = 110
# The README shows the card 860 px wide; twice that keeps its text sharp on high-density screens.
CARD_WIDTH_PX = 1720
CARD_MAX_BYTES = 500_000


def render(pdf: Path, out: Path, dpi: int) -> None:
    """Write page 1 of `pdf` to `out` as a PNG at `dpi` and print its size."""
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=dpi).save(out)
    report_size(out)


def report_size(out: Path) -> None:
    """Print the repo-relative path and size of a written file."""
    print(f"{out.relative_to(ROOT).as_posix()}: {out.stat().st_size // 1024} KB")


def write_example_card() -> None:
    """Compile the README example card in light and dark and write it as two PNGs.

    Unlike the other images, this one needs a TeX installation: latexmk, pdfLaTeX, and the
    sourcesanspro, inconsolata and tcolorbox packages. The card (docs/assets/src/example-card.tex)
    takes its span marks and colours from report/examples.tex. Both files are copied to a
    temporary folder first, because pdfTeX cannot open files under the repository's non-ASCII path.
    """
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        raise SystemExit("latexmk not found: the README example card needs a TeX installation")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copy(ROOT / "report" / "examples.tex", work)
        shutil.copy(OUT / "src" / "example-card.tex", work)
        for theme in ("light", "dark"):
            job = work / f"example-{theme}.tex"
            job.write_text(rf"\def\extheme{{{theme}}}\input{{example-card}}", encoding="utf-8")
            cmd = [latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", job.name]
            subprocess.run(cmd, cwd=work, check=True, capture_output=True)
            out = OUT / f"example-{theme}.png"
            with pymupdf.open(job.with_suffix(".pdf")) as doc:
                zoom = CARD_WIDTH_PX / doc[0].rect.width
                doc[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True).save(out)
            assert out.stat().st_size < CARD_MAX_BYTES, f"{out.name} is too large for the README"
            report_size(out)


def main() -> None:
    """Render every figure, the report's first page and the README example card."""
    OUT.mkdir(parents=True, exist_ok=True)
    for fig in sorted((ROOT / "report" / "figures").glob("fig*.pdf")):
        render(fig, OUT / f"{fig.stem}.png", FIGURE_DPI)
    render(ROOT / "report" / "main.pdf", OUT / "report-page1.png", PAGE_DPI)
    write_example_card()


if __name__ == "__main__":
    main()
