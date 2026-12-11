"""Tests for the live judge controls: the resizable limit, the AIMD controller and the endpoint."""

# pylint: disable=missing-function-docstring,protected-access  # _congestion: the error rule
from __future__ import annotations

import json
import os
import random
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from openai import APIConnectionError, BadRequestError
from openai.types.chat import ChatCompletion

from fakes import http
from readability_overoptimization import throttle
from readability_overoptimization.throttle import Climber, DrainedError, Throttle


@dataclass
class FakeRaw:
    """Stands in for the raw response the client returns with ``with_raw_response``."""

    tokens: int | None = 100
    retries_taken: int = 0

    def parse(self) -> ChatCompletion:
        usage = None
        if self.tokens is not None:
            usage = {"completion_tokens": self.tokens, "prompt_tokens": 1, "total_tokens": 1}
        return ChatCompletion.model_validate(
            {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": []}
            | {"usage": usage}
        )


def _until(done: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 5
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_limit_pause_and_resume_start_calls_and_never_stop_running_ones() -> None:
    gate, hold = Throttle(2, 4), threading.Event()

    def create() -> FakeRaw:
        hold.wait(5)
        return FakeRaw()

    call = gate.wrap(create)
    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    _until(lambda: gate.started == 2)
    time.sleep(0.05)
    assert (gate.started, gate.in_flight) == (2, 2)
    gate.set_limit(3)
    _until(lambda: gate.started == 3)
    gate.pause()
    gate.set_limit(4)
    time.sleep(0.05)
    assert gate.started == 3  # paused: no new call starts
    gate.set_limit(0)
    gate.resume()
    time.sleep(0.05)
    assert gate.started == 3  # a limit of 0 pauses too
    gate.set_limit(4)
    _until(lambda: gate.started == 4)
    hold.set()
    for t in threads:
        t.join(5)
    assert (gate.done, gate.in_flight, gate.failed) == (4, 0, 0)
    for bad in (5, -1, True, "2"):
        with pytest.raises(ValueError, match="from 0 to 4"):
            gate.set_limit(bad)


def test_drain_lets_running_calls_finish_and_refuses_waiting_ones() -> None:
    gate, hold = Throttle(1, 1), threading.Event()
    results: list[object] = []

    def create() -> FakeRaw:
        hold.wait(5)
        return FakeRaw(tokens=7)

    def run() -> None:
        try:
            results.append(gate.wrap(create)().usage)
        except DrainedError as err:
            results.append(err)

    first = threading.Thread(target=run)
    first.start()
    _until(lambda: gate.in_flight == 1)
    second = threading.Thread(target=run)
    second.start()
    gate.drain()
    second.join(5)
    assert isinstance(results[0], DrainedError)
    hold.set()
    first.join(5)
    assert getattr(results[1], "completion_tokens", None) == 7
    assert (gate.started, gate.done) == (1, 1)
    with pytest.raises(DrainedError):
        gate.wrap(create)()


def test_failures_and_hidden_retries_are_counted() -> None:
    gate = Throttle(2, 2)

    def broken() -> FakeRaw:
        raise APIConnectionError(request=http.Request("POST", "http://fake"))

    with pytest.raises(APIConnectionError):
        gate.wrap(broken)()
    gate.wrap(lambda: FakeRaw(retries_taken=2))()
    assert (gate.failed, gate.done, gate.retries, gate.in_flight) == (1, 1, 2, 0)


def test_stats_report_throughput_latency_and_tokens() -> None:
    now = [1000.0]
    gate = Throttle(4, 8, clock=lambda: now[0])
    gate.rows_done, gate.rows_total = 10, 100
    for seconds, tokens in ((1.0, 100), (2.0, None), (3.0, 300), (10.0, 200)):
        start = now[0]

        def create(s: float = seconds, k: int | None = tokens) -> FakeRaw:
            now[0] += s
            return FakeRaw(tokens=k)

        gate.wrap(create)()
        assert now[0] == start + seconds
    for t in (1100.0, 1500.0, 1580.0):
        now[0] = t
        gate.row_done()
    now[0] = 1600.0
    stats = gate.stats()
    assert stats["rows"] == {"done": 13, "total": 100}
    # The first row is 500 s old: in the 10-minute rate, not the 1-minute one.
    assert stats["rows_per_min"] == {"1m": 1.0, "10m": 0.3}
    assert stats["tokens_per_s"] == {"1m": 0.0, "10m": 1.0}
    assert stats["latency_s"] == {"p50": 3.0, "p95": 10.0}
    assert stats["completion_tokens_mean"] == 200
    assert (stats["limit"], stats["ceiling"], stats["paused"]) == (4, 8, False)
    assert stats["adaptive"] is None
    assert stats["uptime_s"] == 600


def _simulate(
    climber: Climber, hours: float, peak: int = 200, fail_above: int | None = None
) -> list[tuple[int, float]]:
    """Run ``climber`` for ``hours`` against a simulated server; return (limit, tokens/s) per s.

    Every call returns 1000 tokens on average and takes 10 s x (1 + (limit / peak)^2), so tokens
    per second, 100 x limit / (1 + (limit / peak)^2), peak at ``peak`` calls at once. Above
    ``fail_above`` calls, one call in ten fails.
    """
    rng = random.Random(0)
    climber.restart(0.0)
    limit, due, trace = 32, 0.0, []
    for second in range(int(hours * 3600)):
        latency = 10 * (1 + (limit / peak) ** 2)
        due += limit / latency  # calls that finish in this second
        for _ in range(int(due)):
            error = fail_above is not None and limit > fail_above and rng.random() < 0.1
            tokens = round(1000 * rng.uniform(0.5, 1.5))
            climber.observe(second, latency * rng.uniform(0.9, 1.1), tokens, error)
        due -= int(due)
        trace.append((limit, 100 * limit / (1 + (limit / peak) ** 2)))
        limit = climber.step(second + 1.0, limit, limit)
    return trace


def test_climber_converges_near_the_throughput_peak() -> None:
    trace = _simulate(Climber(1, 512), hours=3)
    last_hour = trace[-3600:]
    peak_tps = 100 * 200 / 2
    assert fmean(tps for _, tps in last_hour) > 0.9 * peak_tps
    assert all(100 <= limit <= 320 for limit, _ in last_hour)
    # It got there within the first hour.
    assert fmean(tps for _, tps in trace[1800:3600]) > 0.85 * peak_tps


def test_climber_backs_off_on_errors_and_stays_under_them() -> None:
    climber = Climber(1, 512)
    trace = _simulate(climber, hours=3, fail_above=80)
    assert climber.ceiling is not None
    last_hours = [limit for limit, _ in trace[3600:]]
    assert max(last_hours) < 100
    assert sum(limit > 80 for limit in last_hours) < 0.1 * len(last_hours)
    assert fmean(last_hours) > 40  # it does not collapse to the floor


def test_climber_holds_when_the_limit_is_not_in_use() -> None:
    climber = Climber(1, 512)
    climber.restart(0.0)
    for t in range(200):
        climber.observe(31.0 + t, 10.0, 1000, False)
    assert climber.step(100.0, 64, 64) == 64  # the window has not lasted 60 s
    assert climber.step(231.0, 64, 8) == 64
    assert climber.why == "idle"


def test_climber_reacts_to_a_jump_in_latency_per_token() -> None:
    climber = Climber(1, 512)
    climber.restart(0.0)
    for t in range(100):
        climber.observe(31.0 + t, 10.0, 1000, False)
    assert climber.step(131.0, 64, 64) == 80  # home measured at 64, probing up
    for t in range(100):
        climber.observe(141.0 + t, 50.0, 1000, False)  # 5x slower per token
    assert climber.step(300.0, 80, 80) == 68  # x 0.85
    assert climber.why == "latency"


def test_throttle_applies_the_controllers_limit() -> None:
    now = [0.0]
    gate = Throttle(1, 64, Climber(1, 64), clock=lambda: now[0])

    def create() -> FakeRaw:
        now[0] += 5.0
        return FakeRaw()

    for _ in range(40):
        gate.wrap(create)()
    assert gate.limit == 2
    state = gate.stats()["adaptive"]
    assert (state["last"], state["target"], state["next_probe"]) == ("probe up", 1, "up")
    gate.set_limit(8)  # set by hand: measure afresh
    assert gate.stats()["adaptive"]["target"] is None


def test_only_overload_errors_count_as_congestion() -> None:
    request = http.Request("POST", "http://fake")
    bad = BadRequestError("bad", response=http.Response(400, request=request), body=None)
    assert not throttle._congestion(bad)
    assert throttle._congestion(APIConnectionError(request=request))


def _post(port: int, path: str, body: bytes = b"{}") -> dict[str, object]:
    with urlopen(Request(f"http://127.0.0.1:{port}{path}", data=body), timeout=5) as resp:
        out: dict[str, object] = json.loads(resp.read())
    return out


def test_endpoint_and_judgectl_control_the_throttle(capsys: pytest.CaptureFixture[str]) -> None:
    gate = Throttle(4, 8)
    server = throttle.serve(gate, 0)
    port = server.server_port

    def ctl(command: str, n: int | None = None) -> dict[str, object]:
        throttle.main([command, *([str(n)] if n is not None else []), "--port", str(port)])
        out: dict[str, object] = json.loads(capsys.readouterr().out)
        return out

    try:
        assert ctl("stats")["limit"] == 4
        assert ctl("limit", 6)["limit"] == 6
        assert ctl("pause")["paused"] is True
        assert ctl("resume")["paused"] is False
        with pytest.raises(SystemExit, match="from 0 to 8"):
            ctl("limit", 9)
        with pytest.raises(SystemExit, match="limit needs N"):
            ctl("limit")
        with pytest.raises(HTTPError, match="400"):
            _post(port, "/limit", b"not json")
        with pytest.raises(HTTPError, match="404"):
            _post(port, "/stop")
        assert ctl("drain")["draining"] is True
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(SystemExit, match=f"no judge on port {port}"):
        ctl("stats")


def test_first_signal_drains_and_second_quits(monkeypatch: pytest.MonkeyPatch) -> None:
    quits: list[int] = []
    monkeypatch.setattr(os, "_exit", quits.append)
    before = signal.getsignal(signal.SIGINT)
    gate = Throttle(1, 1)
    with throttle.controls(gate, None):
        signal.raise_signal(signal.SIGINT)
        assert gate.draining and not quits
        signal.raise_signal(signal.SIGINT)
        assert quits == [130]
    assert signal.getsignal(signal.SIGINT) is before
