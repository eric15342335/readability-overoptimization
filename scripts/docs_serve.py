"""Serve the built docs site under its GitHub Pages path, for the accessibility checks.

Run from anywhere:  uv run --no-project python scripts/docs_serve.py [PORT]   (standard library
only). Serves site/ at http://127.0.0.1:PORT/readability-overoptimization/, the path of site_url in
zensical.toml, and answers a missing page with site/404.html and status 404, as Pages does. The
built 404 page links its styles and scripts by that absolute path, so a server at / would show it
unstyled. lighthouserc.json starts it; scripts/docs_a11y.py imports serve().
"""

from __future__ import annotations

import sys
import threading
import tomllib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
with (ROOT / "zensical.toml").open("rb") as _f:
    PREFIX = urlsplit(
        tomllib.load(_f)["project"]["site_url"]
    ).path  # "/readability-overoptimization/"


class _Handler(SimpleHTTPRequestHandler):
    """Map PREFIX to the site folder and answer missing files with the site's 404 page."""

    def translate_path(self, path: str) -> str:
        """Drop PREFIX; a path outside it maps to a file that does not exist."""
        if not path.startswith(PREFIX):
            return str(Path(self.directory) / "not-under-the-site-path")
        return super().translate_path("/" + path.removeprefix(PREFIX))

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Send site/404.html as the body of a 404, as GitHub Pages does."""
        page = Path(self.directory) / "404.html"
        if code != 404 or not page.is_file():
            super().send_error(code, message, explain)
            return
        body = page.read_bytes()
        self.send_response(404)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401
        """Keep the request log out of the check output."""


def serve(site: Path = SITE, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Start serving `site` in a background thread; return the server and the site's base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", port), partial(_Handler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}{PREFIX}"


if __name__ == "__main__":
    assert (SITE / "index.html").is_file(), f"no built site in {SITE}: run zensical build"
    _server, url = serve(port=int(sys.argv[1]) if len(sys.argv) > 1 else 8000)
    print(f"docs site ready at {url}", flush=True)  # lighthouserc.json waits for "ready"
    threading.Event().wait()
