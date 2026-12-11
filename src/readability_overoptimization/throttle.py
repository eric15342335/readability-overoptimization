"""Live control of the judge's API calls: a resizable limit, run statistics and a local endpoint.

``Throttle`` wraps every judge call and lets at most ``limit`` of them run at once; the thread
pool size is the ceiling. A limit of 0, or a pause, starts no new call and lets running ones
finish. A drain does the same for good: waiting calls raise ``DrainedError`` and the run exits with
``DRAINED``. ``Climber`` can move the limit on its own. ``controls`` serves the throttle on
127.0.0.1 (``GET /stats``; ``POST /pause``, ``/resume``, ``/drain``, ``/limit {"n": N}``) and
turns the first Ctrl+C or SIGTERM into a drain; ``main`` is the ``judgectl`` client.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import fmean, median
from types import FrameType
from typing import Any, NamedTuple, ParamSpec, Protocol, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openai import APIStatusError
from openai.types.chat import ChatCompletion

DRAINED = 75  # exit code after a drain (EX_TEMPFAIL): rows are missing on purpose, do not go on
C0 = 256  # tokens added to every answer's length, to absorb prefill, network and queue overhead

P = ParamSpec("P")
T_co = TypeVar("T_co", covariant=True)


class Raw(Protocol[T_co]):
    """What ``with_raw_response`` returns: the reply and how often the client retried it."""

    @property
    def retries_taken(self) -> int:
        """Retries the client made before this response."""

    def parse(self) -> T_co:
        """Return the parsed reply."""


class DrainedError(Exception):
    """Raised instead of starting a call once a drain has begun."""


class Ref(NamedTuple):
    """A measured limit: its mean latency per output token and its tokens per second."""

    limit: int
    u: float
    tps: float

    @property
    def score(self) -> float:
        """Limit over latency per token: by Little's law, proportional to tokens per second."""
        return self.limit / self.u


@dataclass
class Climber:  # pylint: disable=too-many-instance-attributes  # window state and what /stats shows
    """Moves the limit between ``lo`` and ``hi`` toward the most output tokens per second.

    Hill climbing on measured throughput, as BBR probes for bandwidth (Cardwell et al., CACM 2017),
    with the multiplicative decrease of AIMD on errors (Netflix concurrency-limits, AIMDLimit).

    The signal is the limit over the median latency per output token. By Little's law it is
    proportional to tokens per second, but unlike a token count it does not move with the mix of
    short and long answers that happen to finish in a window. A window opens one median latency
    after a change and closes after max(30, 2 x limit) calls and max(60 s, 3 latencies). A limit
    is judged on the mean of its last three windows, and on two at least.

    From a measured home limit the controller probes up or down. Until the first failed probe or
    error it climbs fast: x1.5 up probes that stay unless they score 10 % below home, so noise
    cannot stall the climb. After that, probes are x1.2 up or /1.2 down and stay only if they
    score at least as well as home. An accepted probe becomes home and the climb goes on the same
    way; a failed one goes back home, holds a window and next probes the other way.

    Errors (failed or retried calls) in max(2, 1 %) of a window's calls cut the limit x0.7. Until
    30 minutes pass without errors, an up probe goes at most halfway to the lowest limit that
    failed, a binary search for the edge. A window whose latency per token is twice home's cuts
    the limit x0.85. A window that kept less than 80 % of the limit busy moves nothing.
    """

    lo: int
    hi: int
    why: str = "start"
    home: Ref | None = None
    up: bool = True  # direction of the next probe
    fast: bool = True  # x1.5 up probes until the first failed probe or error
    hold: int = 0  # home windows to wait before the next probe
    ceiling: int | None = None
    _cut_at: float = -math.inf
    _settle: float = 30.0  # median call latency of the last window
    _from: float = 0.0
    _tokens: int = 0
    _u: list[float] = field(default_factory=list)
    _latency: list[float] = field(default_factory=list)
    _errors: int = 0
    _windows: list[tuple[float, float]] = field(default_factory=list)  # (u, tps) at this limit

    def restart(self, now: float) -> None:
        """Measure afresh: the limit was set from outside at ``now``."""
        self.home, self._windows = None, []
        self._open(now + self._settle)

    def _open(self, start: float) -> None:
        self._from, self._tokens, self._u, self._latency, self._errors = start, 0, [], [], 0

    def observe(self, finished: float, latency: float, tokens: int | None, error: bool) -> None:
        """Record one call that finished at ``finished``."""
        if finished < self._from:
            return  # still settling after a change
        if error:
            self._errors += 1
            return
        self._tokens += tokens or 0
        self._latency.append(latency)
        self._u.append(latency / ((tokens or 0) + C0))

    def step(self, now: float, limit: int, in_flight: int) -> int:
        """Return the new limit, which is ``limit`` until a window closes."""
        n = len(self._latency) + self._errors
        if n < max(30, 2 * limit) or now - self._from < max(60.0, 3 * self._settle):
            return limit
        window = (median(self._u or [math.inf]), self._tokens / (now - self._from))
        errors = self._errors >= max(2, 0.01 * n)
        self._settle = median(self._latency) if self._latency else self._settle
        new, self.why = self._decide(now, limit, in_flight, window, errors)
        if new != limit:
            self._windows = []
        self._open(now + self._settle if new != limit else now)
        return new

    def _decide(
        self, now: float, limit: int, in_flight: int, window: tuple[float, float], errors: bool
    ) -> tuple[int, str]:
        if self.ceiling is not None and now - self._cut_at > 1800:
            self.ceiling = None  # the server may have room again
        if errors:
            self.ceiling = min(limit, self.ceiling or limit)
            self._cut_at, self.home, self.hold, self.up, self.fast = now, None, 2, True, False
            return max(self.lo, int(limit * 0.7)), "errors"
        if self.home and window[0] > 2 * self.home.u:
            self.home = None
            return max(self.lo, int(limit * 0.85)), "latency"
        if window[1] <= 0 or in_flight < 0.8 * limit:
            return limit, "idle"
        self._windows.append(window)
        if len(self._windows) < 2:
            return limit, "measuring"
        last = self._windows[-3:]
        return self._climb(Ref(limit, fmean(u for u, _ in last), fmean(t for _, t in last)))

    def _climb(self, seen: Ref) -> tuple[int, str]:
        limit, home = seen.limit, self.home
        if home is None or limit == home.limit:
            self.home = seen
            if self.hold:
                self.hold -= 1
                return limit, "hold"
            return self._probe(limit)
        needed = 0.9 * home.score if limit > home.limit and self.fast else home.score
        if seen.score >= needed:
            self.home = seen
            return self._probe(limit)
        self.up, self.hold, self.fast = limit < home.limit, 1, False
        return home.limit, "back"

    def _probe(self, limit: int) -> tuple[int, str]:
        cap = self.hi if self.ceiling is None else min(self.hi, (limit + self.ceiling) // 2)
        grow = 1.5 if self.fast else 1.2
        for up in (self.up, not self.up):
            new = min(cap, math.ceil(limit * grow)) if up else max(self.lo, int(limit / 1.2))
            if (new > limit) if up else (new < limit):
                self.up = up
                return new, "probe up" if up else "probe down"
        return limit, "hold"

    def state(self) -> dict[str, Any]:
        """Return the controller's state for ``/stats``."""
        home = self.home
        return {
            "lo": self.lo,
            "hi": self.hi,
            "last": self.why,
            "target": home.limit if home else None,
            "target_tokens_per_s": round(home.tps, 1) if home else None,
            "next_probe": ("up x1.5" if self.fast else "up") if self.up else "down",
            "hold": self.hold,
            "ceiling": self.ceiling,
            "window_calls": len(self._latency) + self._errors,
            "windows_at_limit": len(self._windows),
        }


def _congestion(err: Exception) -> bool:
    """Tell whether ``err`` says the server is overloaded: not a 4xx other than 408 or 429."""
    if isinstance(err, APIStatusError):
        return err.status_code in {408, 429} or err.status_code >= 500
    return True


def _push(events: deque[tuple[float, int]], now: float, weight: int) -> None:
    """Append an event at ``now`` and forget those older than 10 minutes."""
    events.append((now, weight))
    while events[0][0] < now - 600:
        events.popleft()


def _rate(events: deque[tuple[float, int]], now: float, span: float, up: float) -> float:
    """Return the summed weight per second of the events of the last ``span`` seconds."""
    return sum(k for t, k in events if t >= now - span) / min(span, up)


def _rank(values: list[float], q: float) -> float | None:
    """Return the nearest-rank ``q`` quantile of sorted ``values``, or None if empty."""
    return round(values[round(q * (len(values) - 1))], 2) if values else None


class Throttle:  # pylint: disable=too-many-instance-attributes  # the counters /stats shows
    """Lets at most ``limit`` (0 to ``ceiling``) wrapped calls run at once and counts them."""

    def __init__(
        self,
        limit: int,
        ceiling: int,
        climber: Climber | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start at ``limit`` calls at once; ``climber`` moves the limit if given."""
        self.limit, self.ceiling, self.climber = min(limit, ceiling), ceiling, climber
        self._clock = clock
        self.paused = self.draining = False
        self.in_flight = self.started = self.done = self.failed = self.retries = 0
        self.rows_done = self.rows_total = self.files_done = self.files_total = 0
        self._calls: deque[tuple[float, int | None]] = deque(maxlen=1000)  # (seconds, tokens)
        self._rows: deque[tuple[float, int]] = deque()  # (finish time, 1), last 10 minutes
        self._tokens: deque[tuple[float, int]] = deque()  # (finish time, tokens), last 10 minutes
        self._cond = threading.Condition()
        self._t0 = clock()
        if climber:
            climber.restart(self._t0)

    def wrap(self, create: Callable[P, Raw[ChatCompletion]]) -> Callable[P, ChatCompletion]:
        """Wrap a ``with_raw_response`` create method so each call waits for a free slot."""

        def call(*args: P.args, **kwargs: P.kwargs) -> ChatCompletion:
            start = self._acquire()
            try:
                raw = create(*args, **kwargs)
                resp = raw.parse()
            except Exception as err:
                self._release(start, 0, None, err)
                raise
            usage = resp.usage.completion_tokens if resp.usage else None
            self._release(start, raw.retries_taken, usage, None)
            return resp

        return call

    def _acquire(self) -> float:
        with self._cond:
            self._cond.wait_for(
                lambda: self.draining or (not self.paused and self.in_flight < self.limit)
            )
            if self.draining:
                raise DrainedError
            self.in_flight += 1
            self.started += 1
        return self._clock()

    def _release(
        self, start: float, retries: int, tokens: int | None, err: Exception | None
    ) -> None:
        now = self._clock()
        with self._cond:
            self.retries += retries
            if err:
                self.failed += 1
            else:
                self.done += 1
                self._calls.append((now - start, tokens))
                _push(self._tokens, now, tokens or 0)
            if self.climber and not self.paused:
                error = retries > 0 or (err is not None and _congestion(err))
                self.climber.observe(now, now - start, tokens, error)
                new = self.climber.step(now, self.limit, self.in_flight)
                if new != self.limit:
                    msg = f"judge: limit {self.limit} -> {new} ({self.climber.why})"
                    print(msg, file=sys.stderr, flush=True)
                    self.limit = new
            self.in_flight -= 1
            self._cond.notify_all()

    def set_limit(self, n: object) -> None:
        """Let ``n`` calls run at once from now on; 0 starts none."""
        if not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= self.ceiling:
            raise ValueError(f"the limit must be an integer from 0 to {self.ceiling}")
        with self._cond:
            self.limit = n
            if self.climber:
                self.climber.restart(self._clock())
            self._cond.notify_all()

    def _flag(self, name: str, value: bool) -> None:
        with self._cond:
            setattr(self, name, value)
            if self.climber:  # a window that spans a pause measures the pause
                self.climber.restart(self._clock())
            self._cond.notify_all()

    def pause(self) -> None:
        """Start no new call until ``resume``; running calls finish."""
        self._flag("paused", True)

    def resume(self) -> None:
        """Start calls again after ``pause``."""
        self._flag("paused", False)

    def drain(self) -> None:
        """Start no new call ever again; waiting calls raise ``DrainedError``."""
        self._flag("draining", True)

    def row_done(self) -> None:
        """Count one verdict row written."""
        with self._cond:
            self.rows_done += 1
            _push(self._rows, self._clock(), 1)

    def stats(self) -> dict[str, Any]:
        """Counters, throughput and latency of the run, as ``GET /stats`` returns them."""
        now = self._clock()
        with self._cond:
            seconds = sorted(s for s, _ in self._calls)
            tokens = [k for _, k in self._calls if k is not None]
            up = max(now - self._t0, 1.0)  # seconds, so the rates of a young run are not inflated
            return {
                "limit": self.limit,
                "ceiling": self.ceiling,
                "paused": self.paused,
                "draining": self.draining,
                "in_flight": self.in_flight,
                "calls": {"started": self.started, "done": self.done, "failed": self.failed},
                "retries": self.retries,
                "rows": {"done": self.rows_done, "total": self.rows_total},
                "files": {"done": self.files_done, "total": self.files_total},
                "rows_per_min": {
                    "1m": round(60 * _rate(self._rows, now, 60, up), 1),
                    "10m": round(60 * _rate(self._rows, now, 600, up), 1),
                },
                "tokens_per_s": {
                    "1m": round(_rate(self._tokens, now, 60, up), 1),
                    "10m": round(_rate(self._tokens, now, 600, up), 1),
                },
                "latency_s": {"p50": _rank(seconds, 0.5), "p95": _rank(seconds, 0.95)},
                "completion_tokens_mean": round(sum(tokens) / len(tokens)) if tokens else None,
                "adaptive": self.climber.state() if self.climber else None,
                "uptime_s": round(now - self._t0),
            }


def completed[T](tasks: Iterable[Future[T]]) -> Iterator[Future[T]]:
    """Yield futures as they finish, like ``as_completed``, but wake every second.

    On Windows a thread blocked on a lock runs no signal handler, so Ctrl+C would otherwise wait
    for the next call to finish, and forever while paused.
    """
    pending = set(tasks)
    while pending:
        finished, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
        yield from finished


def serve(gate: Throttle, port: int) -> ThreadingHTTPServer:
    """Serve ``gate`` on 127.0.0.1:``port`` (0: any free port) from a daemon thread."""

    class Handler(BaseHTTPRequestHandler):
        """JSON in, the run's statistics out."""

        def do_GET(self) -> None:  # pylint: disable=invalid-name  # the stdlib's name
            """Answer ``/stats``."""
            if self.path == "/stats":
                self._send(200, gate.stats())
            else:
                self._send(404, {"error": f"no route GET {self.path}"})

        def do_POST(self) -> None:  # pylint: disable=invalid-name
            """Run one action, then answer with the statistics."""
            actions: dict[str, Callable[[dict[str, Any]], None]] = {
                "/pause": lambda _: gate.pause(),
                "/resume": lambda _: gate.resume(),
                "/drain": lambda _: gate.drain(),
                "/limit": lambda body: gate.set_limit(body["n"]),
            }
            if self.path not in actions:
                self._send(404, {"error": f"no route POST {self.path}"})
                return
            try:
                size = int(self.headers.get("Content-Length") or 0)
                actions[self.path](json.loads(self.rfile.read(size) or b"{}"))
            except (ValueError, KeyError, TypeError) as err:
                self._send(400, {"error": str(err)})
                return
            self._send(200, gate.stats())

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, indent=1).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ANN401
            """Keep the judge's stderr for the judge."""

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, bound = server.server_address[:2]
    print(f"judge: control on http://{host!s}:{bound}", file=sys.stderr, flush=True)
    return server


def saved_limit(state: Path | None) -> int | None:
    """Return the limit a ``controls`` block saved in ``state``, if there is one."""
    if state is None or not state.exists():
        return None
    limit = json.loads(state.read_text(encoding="utf-8"))["limit"]
    return limit if isinstance(limit, int) and limit > 0 else None


@contextmanager
def controls(gate: Throttle | None, port: int | None, state: Path | None = None) -> Iterator[None]:
    """Serve ``gate`` while the block runs and drain it on the first Ctrl+C or SIGTERM.

    The second signal quits at once; rows already written stay, as after any crash. At the end
    the climber's home limit goes to ``state``, so the next run starts from it.
    """
    if gate is None:
        yield
        return
    server = serve(gate, port) if port is not None else None

    def on_signal(_signum: int, _frame: FrameType | None) -> None:
        if gate.draining:
            os._exit(130)
        print("judge: draining; a second Ctrl+C quits at once", file=sys.stderr, flush=True)
        gate.drain()

    old = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
        if state and gate.climber and gate.climber.home:
            state.write_text(json.dumps({"limit": gate.climber.home.limit}) + "\n", "utf-8")
        if server:
            server.shutdown()
            server.server_close()


def ctl(args: argparse.Namespace) -> None:
    """Send one ``judgectl`` command to a running judge and print its statistics."""
    if args.command == "limit" and args.n is None:
        raise SystemExit("judgectl: limit needs N")
    body = None if args.command == "stats" else json.dumps({"n": args.n}).encode()
    request = Request(f"http://127.0.0.1:{args.port}/{args.command}", data=body)
    try:
        with urlopen(request, timeout=10) as resp:
            print(resp.read().decode())
    except HTTPError as err:
        raise SystemExit(f"judgectl: {err.read().decode()}") from err
    except URLError as err:
        raise SystemExit(f"judgectl: no judge on port {args.port} ({err.reason})") from err


def main(argv: list[str] | None = None) -> None:
    """Run ``judgectl``; it imports only this module, so it starts in about a second."""
    p = argparse.ArgumentParser(prog="judgectl", description="control a judge run live")
    p.add_argument("command", choices=("stats", "pause", "resume", "limit", "drain"))
    p.add_argument("n", type=int, nargs="?", help="the new limit, for limit")
    p.add_argument("--port", type=int, default=8765, help="the judge's --control-port")
    ctl(p.parse_args(argv))


if __name__ == "__main__":
    main()
