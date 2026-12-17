"""Render the README hero image in light and dark, and the GitHub social preview.

Run from anywhere:  uv run --group images poe images   (or  uv run --group images python
scripts/docs_hero.py). The images group holds Playwright, so leave UV_NO_SYNC unset the first
time. Needs Bun on PATH and Google Chrome installed (Playwright drives it through
channel "chrome", so no browser download).

Reads results/summary/*.csv, checks every number the image shows, and writes them to
scripts/hero/src/data.json. Builds the React page in scripts/hero/ with Bun and Vite, opens it in
Chrome, measures the layout (text size, overlap, overflow, contrast, fonts; scripts/hero/checks.js)
and screenshots it to docs/assets/hero-light.png, hero-dark.png and social-preview.png.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from functools import cache
from pathlib import Path
from typing import Any, Literal

from playwright.sync_api import Page, Route, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"
SUMMARY = ROOT / "results" / "summary"
APP = ROOT / "scripts" / "hero"
DIST = APP / "dist"
HOST = "http://hero.invalid/"  # never resolved: Playwright answers every request from DIST
CANVAS = (1200, 640)  # css px; the PNGs are 1.5x, so GitHub's ~900 px column shows them sharp
SCALE = 1.5
SOCIAL = (1280, 640)
THEMES: tuple[Literal["light", "dark"], ...] = ("light", "dark")
# The starting model judged against itself on test: 95% CI of G (report, Table 1, step 0).
# Not in results/summary/: the self-comparison has no row there.
NOISE_BAND = (-0.24, 0.15)


@cache
def _rows(name: str) -> tuple[dict[str, str], ...]:
    with (SUMMARY / name).open(newline="", encoding="utf-8") as f:
        return tuple(csv.DictReader(f))


def _value(name: str, column: str, **match: str) -> float:
    """Return `column` of the one row of summary table `name` that matches every `match`."""
    hits = [r for r in _rows(name) if all(r[k] == v for k, v in match.items())]
    assert len(hits) == 1, f"{name} {match}: {len(hits)} rows"
    return float(hits[0][column])


def hero_data() -> dict[str, Any]:
    """Read every number the hero shows and check it against the values its wording relies on."""
    test, judge, split = "table-test.csv", "table-test-aijudge.csv", "split-criterion.csv"
    first = {"reward_kind": "unbounded", "guards": "0", "kl_coef": "0.0", "seed": "1"}
    last = {**first, "step": "300"}
    band = {**last, "reward_kind": "band"}
    grade6 = _value(test, "G", **band)
    assert grade6 == _value(test, "G", **{**band, "seed": "2"}), "grade-6 seeds differ"
    steps = ("10", "30", "60")
    data: dict[str, Any] = {
        "grade": {
            "source": _value(test, "fkgl_source", **last),
            "start": _value("teacher-fkgl.csv", "fkgl_mean", rewrites="pi0"),
            "judge1": _value(judge, "fkgl_rewrite", seed="1", step="300"),
            "judge2": _value(judge, "fkgl_rewrite", seed="2", step="300"),
            "formula": _value(test, "fkgl_rewrite", **last),
        },
        "steps": [int(s) for s in steps],
        "simplicity": [
            _value(split, "G", reward_kind="unbounded", criterion="simplicity", step=s)
            for s in steps
        ],
        "faithfulness": [
            _value(split, "G", reward_kind="unbounded", criterion="faithfulness", step=s)
            for s in steps
        ],
        "quality": {
            "judge1": _value(judge, "G", seed="1", step="300"),
            "judge2": _value(judge, "G", seed="2", step="300"),
            "grade6KL": _value(test, "G", **{**band, "kl_coef": "0.05"}),
            "formulaKL": _value(test, "G", **{**last, "kl_coef": "0.05"}),
            "grade6": grade6,
            "formula": _value(test, "G", **last),
        },
        "noise": list(NOISE_BAND),
        "pairs": int(_value(test, "rows", **last)),
        "devPairs": int(
            _value(split, "pairs", reward_kind="unbounded", criterion="faithfulness", step="30")
        ),
        "rho": _value("judge-agreement-summary.csv", "spearman_win_rate"),
    }
    _check_data(data)
    return data


def _check_data(data: dict[str, Any]) -> None:
    """Assert that the tables still give the numbers the hero's fixed wording relies on."""
    assert [f"{v:.2f}" for v in data["grade"].values()] == [
        "14.00",
        "9.74",
        "7.68",
        "8.21",
        "-3.40",
    ]
    assert [f"{v:+.2f}" for v in data["quality"].values()] == [
        "+0.17",
        "+0.58",
        "-0.41",
        "-1.13",
        "-4.78",
        "-6.40",
    ]
    assert [f"{v:+.2f}" for v in data["simplicity"]] == ["+1.53", "+1.79", "-0.70"]
    assert [f"{v:+.2f}" for v in data["faithfulness"]] == ["-0.89", "-3.67", "-5.30"]
    assert f"{data['rho']:.3f}" == "0.990"
    assert data["pairs"] == 300 and data["devPairs"] == 100


def build(data: dict[str, Any]) -> None:
    """Write the numbers for the page and build it into scripts/hero/dist/."""
    (APP / "src" / "data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    bun = shutil.which("bun")
    assert bun, "Bun is not on PATH: https://bun.sh"
    subprocess.run([bun, "install", "--frozen-lockfile"], cwd=APP, check=True)
    subprocess.run([bun, "run", "build"], cwd=APP, check=True)


def _serve(route: Route) -> None:
    """Answer a request to HOST from the built files in DIST."""
    path = route.request.url.removeprefix(HOST).split("?")[0] or "index.html"
    file = (DIST / path).resolve()
    assert file.is_relative_to(DIST.resolve()) and file.is_file(), f"not in dist/: {path}"
    route.fulfill(path=file)


def _shoot(page: Page, query: str, out: Path) -> None:
    """Load the page with `query`, run the layout checks and screenshot the hero to `out`."""
    page.goto(f"{HOST}index.html?{query}")
    page.wait_for_function("document.fonts.status === 'loaded' && window.heroReady === true")
    failures: list[str] = page.evaluate((APP / "checks.js").read_text(encoding="utf-8"))
    assert not failures, f"{out.name}:\n  " + "\n  ".join(failures)
    page.locator("#shot").screenshot(path=out, animations="disabled")
    print(f"{out.relative_to(ROOT).as_posix()}: {out.stat().st_size // 1024} KB")


def write_hero() -> None:
    """Build the page and write the light and dark hero PNGs and the social preview."""
    build(hero_data())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for name in THEMES:
            page = browser.new_page(
                viewport={"width": CANVAS[0], "height": CANVAS[1]},
                device_scale_factor=SCALE,
                color_scheme=name,
            )
            page.route(f"{HOST}**", _serve)
            _shoot(page, f"theme={name}", OUT / f"hero-{name}.png")
            assert (OUT / f"hero-{name}.png").stat().st_size < 500_000, f"hero-{name} too large"
        page = browser.new_page(viewport={"width": SOCIAL[0], "height": SOCIAL[1]})
        page.route(f"{HOST}**", _serve)
        _shoot(page, "theme=light&social=1", OUT / "social-preview.png")
        browser.close()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write_hero()
