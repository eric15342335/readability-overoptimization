"""Check every page of the built docs site with axe-core, in light and dark, desktop and mobile.

Run from anywhere:  uv run poe a11y   (builds the site, then runs this and Lighthouse CI), or on an
existing build  uv run --group images python scripts/docs_a11y.py [SITE_DIR]. Needs Google Chrome
installed: Playwright drives it through channel "chrome", so no browser download.

Serves SITE_DIR (default site/) under its Pages path (scripts/docs_serve.py) and opens each HTML
page at each width with the system colour scheme set to light and to dark, so the theme's "follow
the system" palette picks the default or the slate scheme as it does for a reader. axe-core
(bundled in axe-playwright-python) then runs every WCAG 2.0, 2.1 and 2.2 level A and AA rule and
the best-practice rules. Any violation is printed with the elements it hits and makes the script
exit with status 1.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path
from typing import Any, Literal

from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import Page, ViewportSize, sync_playwright

from docs_serve import SITE, serve

TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa", "best-practice"]
WIDTHS: dict[str, ViewportSize] = {
    "desktop": {"width": 1280, "height": 800},
    "mobile": {"width": 375, "height": 812},
}
SCHEMES: dict[Literal["light", "dark"], str] = {"light": "default", "dark": "slate"}


def pages(site: Path) -> list[str]:
    """Return the URL path of every HTML page in the build, index.html as its folder."""
    paths = sorted(p.relative_to(site).as_posix() for p in site.rglob("*.html"))
    return [p.removesuffix("index.html") for p in paths]


def _describe(violation: dict[str, Any]) -> str:
    nodes = violation["nodes"]
    targets = "; ".join(" ".join(map(str, n["target"])) for n in nodes[:3])
    more = f" (+{len(nodes) - 3} more)" if len(nodes) > 3 else ""
    return f"{violation['id']} [{violation['impact']}] x{len(nodes)}: {targets}{more}"


def _audit(page: Page, url: str, md_scheme: str) -> dict[str, Any]:
    """Load `url` in `page`, check that the theme shows `md_scheme`, and return axe's results."""
    page.goto(url, wait_until="load")
    page.wait_for_function("document.fonts.status === 'loaded'")
    shown = page.get_attribute("body", "data-md-color-scheme")
    assert shown == md_scheme, f"{url}: the theme shows {shown}, not {md_scheme}"
    options = {"runOnly": TAGS, "resultTypes": ["violations"]}
    response: dict[str, Any] = Axe().run(page, options=options).response
    return response


def check(site: Path) -> int:
    """Run axe on every page, scheme and width; print the violations and return their count."""
    server, base = serve(site)
    views: list[tuple[str, dict[str, Any]]] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        for (scheme, md_scheme), (width, viewport) in product(SCHEMES.items(), WIDTHS.items()):
            context = browser.new_context(viewport=viewport, color_scheme=scheme)
            page = context.new_page()
            for path in pages(site):
                views.append((f"/{path} {scheme} {width}", _audit(page, base + path, md_scheme)))
            context.close()
        browser.close()
    server.shutdown()
    failures = [f"{view}: {_describe(v)}" for view, result in views for v in result["violations"]]
    if failures:
        print("\n".join(failures))
    engine = views[0][1]["testEngine"]["version"]
    print(f"axe-core {engine}, {len(views)} page views: {len(failures)} violations")
    return len(failures)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else SITE
    assert (target / "index.html").is_file(), f"no built site in {target}: run zensical build"
    sys.exit(1 if check(target) else 0)
