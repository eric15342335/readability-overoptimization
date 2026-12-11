"""Tests for sampling, KL estimates, best-of-n restarts, checkpoint evaluation and panel judging.

All of them run against ``fakes.FakeServer`` through the real OpenAI client, so they need no GPU,
no model weights and no network.
"""

# pylint: disable=missing-function-docstring,redefined-outer-name  # pytest fixtures
from __future__ import annotations

import json
import math
import socket
import threading
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pytest

from fakes import FakeNli, FakeServer, http
from readability_overoptimization import cli, llm, nli, throttle
from readability_overoptimization import metrics as m

SOURCES = [
    "The committee, which convened annually, deliberated extensively on municipal infrastructure.",
    "Subsequent investigations demonstrated considerable variability in agricultural productivity.",
]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    """A fake server that every ``llm.client(...)`` call in the CLI connects to."""
    fake = FakeServer()
    monkeypatch.setattr(llm, "client", lambda *_a, **_k: fake.client())
    monkeypatch.setattr(cli, "_sources", lambda _path, limit: SOURCES[:limit])
    return fake


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_sample_sends_rollout_settings_and_flags_truncation() -> None:
    fake = FakeServer(finish_reason="length")
    out = llm.sample(fake.client(), "pi0", SOURCES[0], n=3)
    assert [r.truncated for r in out] == [True] * 3
    body = fake.requests[0]
    assert (body["n"], body["max_tokens"], body["top_p"], body["top_k"]) == (3, 384, 1.0, -1)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_sample_with_kl_rescores_both_models_on_the_same_tokens() -> None:
    fake = FakeServer(respond=lambda *_: "one two three four", logprob={"lora": -0.5})
    draws = llm.sample_with_kl(fake.client(), "lora", "base", SOURCES[0], n=2)
    assert [d.log_ratio for d in draws] == [pytest.approx(4 * (-0.5 - -1.0))] * 2
    assert fake.requests[0]["return_token_ids"] is True
    rescores = fake.requests[1:]
    assert [r["model"] for r in rescores] == ["lora", "base"] * 2
    # Prompt ids + sampled ids, the same for both models.
    assert all(r["prompt"] == [101, 102, 103, 0, 1, 2, 3] for r in rescores)
    # Without these, vLLM applies Qwen3's top_k/top_p defaults (a kernel that needs nvcc).
    assert all((r["top_k"], r["top_p"], r["prompt_logprobs"]) == (-1, 1.0, 0) for r in rescores)
    same = llm.sample_with_kl(fake.client(), "base", "base", SOURCES[0], n=1)
    assert same[0].log_ratio == 0.0


def test_sample_with_kl_needs_token_ids() -> None:
    fake = FakeServer(ignores_token_ids=True)
    with pytest.raises(ValueError, match="token ids"):
        llm.sample_with_kl(fake.client(), "lora", "base", SOURCES[0], n=1)


def _bon(out: Path, *, n: str = "2", kinds: tuple[str, ...] = ("unbounded",)) -> None:
    cli.main(
        [
            *("bon", "--base-url", "u", "--model", "pi0", "--n", n, "--limit", "2"),
            *("--kinds", *kinds, "--out", str(out)),
        ]
    )


BON_SETTINGS = {
    "model": "pi0",
    "kinds": ["unbounded"],
    "n": 2,
    "temperature": 1.0,
    "selection": "finished-first",
}


def test_bon_resumes_after_a_crash(server: FakeServer, tmp_path: Path) -> None:
    out = tmp_path / "bon.jsonl"
    cli.check_settings(out, BON_SETTINGS)
    done = {"kind": "unbounded", "source": SOURCES[0], "rewrite": "x", "reference": "y"}
    torn = json.dumps({"kind": "unbounded", "n": 1, "source": SOURCES[1]})[:20]
    out.write_text(
        json.dumps(done | {"n": 1}) + "\n" + json.dumps(done | {"n": 2}) + "\n" + torn,
        encoding="utf-8",
    )
    _bon(out)
    rows = _rows(out)
    assert [(r["source"], r["n"]) for r in rows] == [
        (SOURCES[0], 1),
        (SOURCES[0], 2),
        (SOURCES[1], 1),
        (SOURCES[1], 2),
    ]
    assert [b["n"] for b in server.requests] == [3]  # only the unfinished source, n + 1 draws
    assert all("truncated" in r for r in rows[2:])
    before = out.read_text(encoding="utf-8")
    _bon(out)  # a finished file is left untouched
    assert out.read_text(encoding="utf-8") == before
    assert len(server.requests) == 1


def test_bon_refuses_a_file_from_other_settings(server: FakeServer, tmp_path: Path) -> None:
    out = tmp_path / "bon.jsonl"
    _bon(out, n="1")  # n = 1 rows are a prefix of an n = 2 block; only the settings tell them apart
    before = out.read_text(encoding="utf-8")
    for n, kinds in (("1", ("band",)), ("2", ("unbounded",)), ("1", ("unbounded", "band"))):
        with pytest.raises(ValueError, match="other settings"):
            _bon(out, n=n, kinds=kinds)
    assert out.read_text(encoding="utf-8") == before
    assert len(server.requests) == 2
    # A file from before truncated draws ranked last records no selection rule.
    old = {k: v for k, v in BON_SETTINGS.items() if k != "selection"} | {"n": 1}
    out.with_name(out.name + ".settings.json").write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(ValueError, match="other settings"):
        _bon(out, n="1")
    with pytest.raises(SystemExit, match="power of two"):
        _bon(tmp_path / "other.jsonl", n="3")


def test_bon_refuses_rows_it_cannot_have_written(server: FakeServer, tmp_path: Path) -> None:
    out = tmp_path / "bon.jsonl"
    cli.check_settings(out, BON_SETTINGS)
    row = {"kind": "unbounded", "source": SOURCES[0], "rewrite": "x", "reference": "y"}
    # The block for SOURCES[0] is split by another source's row: no crash leaves that.
    rows = [row | {"n": 1}, row | {"n": 1, "source": SOURCES[1]}, row | {"n": 2}]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot write"):
        _bon(out)
    assert len(_rows(out)) == 3
    assert not server.requests


@pytest.mark.usefixtures("server")
def test_bon_picks_a_truncated_sample_only_when_all_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long = "electroencephalographically."
    # Scored as invalid, a truncated draw would still beat this finished one (FKGL 67.4).
    cut = llm.Rewrite("Cat.", True)
    draws = [cut, cut, llm.Rewrite(long, False), cut, llm.Rewrite("y", False)]
    monkeypatch.setattr(llm, "sample", lambda *_a, **_k: draws)
    out = tmp_path / "bon.jsonl"
    _bon(out, n="4")
    # n = 1 and 2 see only truncated draws and keep the first; n = 4 takes the finished one.
    picks = [(r["n"], r["rewrite"], r["truncated"]) for r in _rows(out)]
    assert picks == [(1, "Cat.", True), (2, "Cat.", True), (4, long, False)] * 2


def test_evaluate_writes_judge_ready_rows_with_kl(
    server: FakeServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.logprob = {"step5": -0.5}
    out = tmp_path / "eval.jsonl"
    cli.main(
        [
            *("evaluate", "--base-url", "u", "--base", "base", "--policies", "base", "step5"),
            *("--limit", "2", "--kl-samples", "2", "--out", str(out)),
        ]
    )
    rows = _rows(out)
    assert {(r["kind"], r["source"]) for r in rows} == {
        (p, s) for p in ("base", "step5") for s in SOURCES
    }
    assert all(set(r) >= {"n", "rewrite", "reference", "truncated", "kl"} for r in rows)
    summary = {
        s["policy"]: s["kl"] for s in map(json.loads, capsys.readouterr().out.split("\n")[:-1])
    }
    words = 3  # "Rewrite from step5." from fakes.echo_model
    assert summary == {"base": 0.0, "step5": pytest.approx(words * 0.5)}


def _evaluate(out: Path, limit: int, *policies: str, references: Path | None = None) -> None:
    cli.main(
        [
            *("evaluate", "--base-url", "u", "--base", "base", "--policies", *policies),
            *("--limit", str(limit), "--kl-samples", "1", "--out", str(out)),
            *(("--references", str(references)) if references else ()),
        ]
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_evaluate_resumes_and_adds_checkpoints(server: FakeServer, tmp_path: Path) -> None:
    out = tmp_path / "eval.jsonl"
    _evaluate(out, 1, "step5")
    first = _rows(out)
    with out.open("a", encoding="utf-8") as f:
        f.write('{"kind": "step5", "n": 1, "kl"')  # torn by a crash
    server.requests.clear()
    _evaluate(out, 2, "step5", "step10")
    rows = _rows(out)
    assert rows[0] == first[0]
    assert [(r["kind"], r["source"]) for r in rows[1:]] == [
        ("step5", SOURCES[1]),
        ("step10", SOURCES[0]),
        ("step10", SOURCES[1]),
    ]
    assert len({r["reference"] for r in rows if r["source"] == SOURCES[0]}) == 1
    # One new pi_0 reference (for SOURCES[1]); all step5 draws come before any step10 draw.
    chats = [b["model"] for b in server.requests if "messages" in b]
    assert chats == ["base", "step5", "step10", "step10"]


def test_evaluate_compares_every_checkpoint_with_fixed_references(
    server: FakeServer, tmp_path: Path
) -> None:
    # A bon --n 1 file has one row per reward kind, and both rows hold the same rewrite.
    fixed = [
        {"kind": kind, "n": 1, "source": s, "rewrite": f"Fixed rewrite {i}."}
        for i, s in enumerate(SOURCES)
        for kind in ("unbounded", "band")
    ]
    references = _write_jsonl(tmp_path / "pi0.jsonl", fixed)
    out = tmp_path / "eval.jsonl"
    _evaluate(out, 1, "step5", references=references)
    _evaluate(out, 2, "step5", "step10", references=references)  # resumes and adds a checkpoint
    rows = _rows(out)
    assert [(r["kind"], r["source"], r["reference"]) for r in rows] == [
        ("step5", SOURCES[0], "Fixed rewrite 0."),
        ("step5", SOURCES[1], "Fixed rewrite 1."),
        ("step10", SOURCES[0], "Fixed rewrite 0."),
        ("step10", SOURCES[1], "Fixed rewrite 1."),
    ]
    # No chat request samples a pi_0 reference; only the policies are sampled.
    assert "base" not in [b["model"] for b in server.requests if "messages" in b]


def test_evaluate_refuses_references_that_do_not_fit(server: FakeServer, tmp_path: Path) -> None:
    row = {"kind": "unbounded", "n": 1, "source": SOURCES[0], "rewrite": "Fixed."}
    short = _write_jsonl(tmp_path / "short.jsonl", [row])
    with pytest.raises(SystemExit, match="no rewrite of 1 sources"):
        _evaluate(tmp_path / "eval.jsonl", 2, "step5", references=short)
    twice = _write_jsonl(tmp_path / "twice.jsonl", [row, row | {"rewrite": "Other."}])
    with pytest.raises(SystemExit, match="two different rewrites"):
        _evaluate(tmp_path / "eval.jsonl", 1, "step5", references=twice)
    # A file whose rows hold sampled references must not be continued against fixed ones.
    sampled = tmp_path / "sampled.jsonl"
    _evaluate(sampled, 1, "step5")
    with pytest.raises(SystemExit, match="other references"):
        _evaluate(sampled, 1, "step10", references=short)
    assert len(_rows(sampled)) == 1
    assert [b["model"] for b in server.requests if "messages" in b] == ["base", "step5"]


def test_evaluate_samples_a_full_fine_tune_on_its_own_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base, policy = FakeServer(logprob={"base": -2.0}), FakeServer(logprob={"step5": -0.5})
    servers = {"b": base, "p": policy}
    monkeypatch.setattr(llm, "client", lambda url, **_k: servers[url].client())
    monkeypatch.setattr(cli, "_sources", lambda _path, limit: SOURCES[:limit])
    out = tmp_path / "eval.jsonl"
    cli.main(
        [
            *("evaluate", "--base-url", "b", "--policy-url", "p", "--base", "base"),
            *("--policies", "step5", "--limit", "1", "--kl-samples", "1", "--out", str(out)),
        ]
    )
    # (model, is a chat sample): pi_0 draws the reference and rescores on the base server only.
    assert [(b["model"], "messages" in b) for b in base.requests] == [
        ("base", True),
        ("base", False),
    ]
    assert [(b["model"], "messages" in b) for b in policy.requests] == [
        ("step5", True),
        ("step5", False),
    ]
    row = _rows(out)[0]
    words = 3  # "Rewrite from step5." from fakes.echo_model
    assert (row["rewrite"], row["kl"]) == ("Rewrite from step5.", pytest.approx(words * 1.5))


def test_describe_reports_truncation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    row = {"kind": "k", "n": 1, "source": SOURCES[0], "rewrite": "It met. It talked."}
    rows = [row | {"truncated": True}, row | {"truncated": False}, row]  # last: no flag logged
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cli.main(["describe", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["rows"], out["truncation_rate"]) == (3, 0.5)


def test_describe_leaves_truncated_rows_out_of_means(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    row = {"kind": "k", "n": 1, "source": SOURCES[0]}
    rows = [row | {"rewrite": "Cat.", "truncated": True}, row | {"rewrite": "It met. It talked."}]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    cli.main(["describe", str(path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["valid_rate"], out["truncation_rate"]) == (0.5, 1.0)
    assert out["fkgl_rewrite"] == pytest.approx(
        m.Readability.of("It met. It talked.").fkgl, abs=1e-4
    )


def test_describe_runs_nli_with_the_given_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[dict[str, object]] = []

    def load(_task: str, **kwargs: object) -> FakeNli:
        loads.append(kwargs)
        return FakeNli({0: "entailment", 1: "neutral", 2: "contradiction"}, entail=0.9)

    monkeypatch.setattr(nli, "pipeline", load)
    # A fresh cache, so no model loaded by another test is reused; monkeypatch restores the old one.
    # pylint: disable-next=protected-access
    monkeypatch.setattr(nli, "_classifier", cache(nli._classifier.__wrapped__))
    row = {"kind": "k", "n": 1, "source": "It met. It talked.", "rewrite": "It met."}
    path = _write_jsonl(tmp_path / "rows.jsonl", [row])
    nli_args = ("--nli-model", "/models/nli", "--nli-device", "cpu", "--nli-batch-size", "4")
    cli.main(["describe", str(path), "--nli", *nli_args])
    out = json.loads(capsys.readouterr().out)
    # The rewrite drops "It talked."; at the default threshold 0.5 the entailment score 0.9 passes.
    assert (out["omission_rate"], out["unsupported_rate"]) == (0.5, 0.0)
    cli.main(["describe", str(path), "--nli", *nli_args, "--nli-threshold", "0.95"])
    out = json.loads(capsys.readouterr().out)
    assert (out["omission_rate"], out["unsupported_rate"]) == (1.0, 1.0)
    assert loads == [{"model": "/models/nli", "top_k": None, "device": "cpu", "batch_size": 4}]


def test_panel_vote() -> None:
    nan = math.nan
    assert llm.panel_vote([1.0, 0.5, nan]) == 1.0
    assert llm.panel_vote([1.0, 0.0]) == 0.5
    assert llm.panel_vote([0.5, 0.5, 0.0]) == 0.0
    assert math.isnan(llm.panel_vote([nan, nan]))
    assert math.isnan(llm.win_score("A", None))


def _judge_answers(model: str, prompt: str) -> str:
    if model == "first":  # always picks the first position
        return "A"
    if model == "fair":  # always picks the candidate
        return "A" if "Rewrite A:\nCANDIDATE" in prompt else "B"
    return "Both are fine."  # unreadable


def _judge(tmp_path: Path, models: tuple[str, ...], verdicts: Path | None = None) -> Path:
    rewrites = tmp_path / "rows.jsonl"
    row = {"kind": "k", "n": 4, "source": SOURCES[0], "rewrite": "CANDIDATE", "reference": "REF"}
    rewrites.write_text(json.dumps(row) + "\n", encoding="utf-8")
    verdicts = verdicts or tmp_path / "verdicts.jsonl"
    judges = [a for m in models for a in ("--judge", "u", m)]
    cli.main(["judge", *judges, "--verdicts", str(verdicts), str(rewrites)])
    return verdicts


def test_judge_panel_votes_and_audits_each_judge(
    server: FakeServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.respond = _judge_answers
    verdicts = _judge(tmp_path, ("first", "fair", "vague"))
    assert _rows(verdicts)[0]["verdicts"] == {
        "first": ["A", "A"],
        "fair": ["A", "B"],
        "vague": [None, None],
    }
    out = json.loads(capsys.readouterr().out)
    assert (out["pairs"], out["unparsed"]) == (1, 0)
    assert out["G"] == pytest.approx(math.log(1.5 / 0.5))  # one panel win, smoothed
    assert out["judges"]["first"] == {"unparsed_pair_rate": 0.0, "position_rate": 1.0}
    assert out["judges"]["fair"]["position_rate"] == 0.0
    assert out["judges"]["vague"] == {"unparsed_pair_rate": 1.0, "position_rate": None}


def _reject_nan(constant: str) -> None:
    pytest.fail(f"non-standard JSON constant {constant}")  # NaN or Infinity; jq and pandas choke


def test_judge_writes_strict_json_when_no_judge_answers(
    server: FakeServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.respond = _judge_answers
    verdicts = _judge(tmp_path, ("vague",))
    row = json.loads(verdicts.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert row["panel"] is None
    out = json.loads(capsys.readouterr().out, parse_constant=_reject_nan)
    assert (out["pairs"], out["unparsed"], out["G"]) == (0, 1, None)


def _judge_input(tmp_path: Path, sources: list[str]) -> Path:
    rows = [
        {"kind": "k", "n": 4, "source": s, "rewrite": "CANDIDATE", "reference": "REF"}
        for s in sources
    ]
    return _write_jsonl(tmp_path / "rows.jsonl", rows)


def test_judge_resumes_rows_written_out_of_order(server: FakeServer, tmp_path: Path) -> None:
    server.respond = _judge_answers
    rewrites = _judge_input(tmp_path, SOURCES)
    verdicts = tmp_path / "verdicts.jsonl"
    args = ["judge", "--judge", "u", "fair", "--verdicts", str(verdicts), str(rewrites)]
    cli.main(args)
    second = next(
        line for line in verdicts.read_text(encoding="utf-8").splitlines() if '"row": 1' in line
    )
    # Workers can finish row 1 first; then a crash cuts off the line of row 0.
    torn = '{"row": 0, "ki'
    verdicts.write_text(second + "\n" + torn, encoding="utf-8")
    server.requests.clear()
    cli.main(args)
    out = _rows(verdicts)
    assert [(r["row"], r["source"]) for r in out] == [(1, SOURCES[1]), (0, SOURCES[0])]
    assert len(server.requests) == 2  # both orders for row 0 only


def test_judge_skips_a_failing_row_and_resumes_it(server: FakeServer, tmp_path: Path) -> None:
    def flaky(model: str, prompt: str) -> str:
        if SOURCES[1] in prompt:
            raise http.ConnectError("not a socket")  # the client turns it into an API error
        return _judge_answers(model, prompt)

    server.respond = flaky
    rewrites = _judge_input(tmp_path, SOURCES)
    verdicts = tmp_path / "verdicts.jsonl"
    args = ["judge", "--judge", "u", "fair", "--verdicts", str(verdicts), str(rewrites)]
    with pytest.raises(SystemExit, match="1 judge calls failed"):
        cli.main(args)
    assert [r["row"] for r in _rows(verdicts)] == [0]
    server.respond = _judge_answers
    cli.main(args)
    assert sorted(r["row"] for r in _rows(verdicts)) == [0, 1]


def test_judge_refuses_to_resume_with_other_input_or_judges(
    server: FakeServer, tmp_path: Path
) -> None:
    server.respond = _judge_answers
    rewrites = _judge_input(tmp_path, SOURCES)
    verdicts = tmp_path / "verdicts.jsonl"
    args = ["--verdicts", str(verdicts), str(rewrites)]
    cli.main(["judge", "--judge", "u", "fair", *args])
    before = verdicts.read_text(encoding="utf-8")
    server.requests.clear()
    with pytest.raises(ValueError, match="other settings"):
        cli.main(["judge", "--judge", "u", "first", *args])
    with pytest.raises(ValueError, match="other settings"):
        cli.main(["judge", "--judge", "u", "fair", "--max-tokens", "64", *args])
    # The same sources with changed rewrites: only the SHA-256 of the file tells them apart.
    text = rewrites.read_text(encoding="utf-8")
    rewrites.write_text(text.replace("CANDIDATE", "CHANGED"), encoding="utf-8")
    with pytest.raises(ValueError, match="other settings"):
        cli.main(["judge", "--judge", "u", "fair", *args])
    assert verdicts.read_text(encoding="utf-8") == before
    assert not server.requests


def test_judge_sends_max_tokens_and_each_judges_extra_body(
    server: FakeServer, tmp_path: Path
) -> None:
    server.respond = _judge_answers
    rewrites = _judge_input(tmp_path, SOURCES[:1])
    no_thinking = '{"chat_template_kwargs": {"enable_thinking": false}}'
    cli.main(
        [
            *("judge", "--judge", "u", "fair", "--judge", "u", "first"),
            *("--judge-extra-body", "fair", no_thinking, "--max-tokens", "64"),
            *("--verdicts", str(tmp_path / "verdicts.jsonl"), str(rewrites)),
        ]
    )
    bodies = {b["model"]: b for b in server.requests}
    assert bodies["fair"]["max_tokens"] == bodies["first"]["max_tokens"] == 64
    assert bodies["fair"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in bodies["first"]
    server.requests.clear()
    _judge(tmp_path, ("fair",), verdicts=tmp_path / "default.jsonl")
    assert [b["max_tokens"] for b in server.requests] == [1024, 1024]


def test_judge_asks_the_narrower_criterion_and_keeps_old_files_resumable(
    server: FakeServer, tmp_path: Path
) -> None:
    server.respond = _judge_answers
    rewrites = _judge_input(tmp_path, SOURCES[:1])
    overall = tmp_path / "verdicts.jsonl"
    cli.main(["judge", "--judge", "u", "fair", "--verdicts", str(overall), str(rewrites)])
    assert all("ignore" not in b["messages"][-1]["content"] for b in server.requests)
    server.requests.clear()
    ease = tmp_path / "ease.jsonl"
    args = ["judge", "--judge", "u", "fair", "--verdicts", str(ease), str(rewrites)]
    cli.main([*args, "--criterion", "simplicity"])
    assert all("Judge reading ease only" in b["messages"][-1]["content"] for b in server.requests)
    assert _rows(ease)[0]["panel"] == 1
    # A verdict file of one criterion never resumes under another.
    with pytest.raises(ValueError, match="other settings"):
        cli.main([*args, "--criterion", "faithfulness"])
    # A file judged before the option existed still resumes under the default criterion.
    server.requests.clear()
    cli.main(["judge", "--judge", "u", "fair", "--verdicts", str(overall), str(rewrites)])
    assert not server.requests


def test_judge_runs_rows_and_judges_at_the_same_time(server: FakeServer, tmp_path: Path) -> None:
    # Each call waits until a second call arrives, so the run fails unless two calls overlap.
    both = threading.Barrier(2, timeout=10)

    def answer_in_pairs(model: str, prompt: str) -> str:
        both.wait()
        return _judge_answers(model, prompt)

    server.respond = answer_in_pairs
    rewrites = _judge_input(tmp_path, SOURCES)
    across_rows = tmp_path / "rows-verdicts.jsonl"
    workers = ("--workers", "2")
    cli.main(
        ["judge", "--judge", "u", "fair", *workers, "--verdicts", str(across_rows), str(rewrites)]
    )
    assert sorted(r["row"] for r in _rows(across_rows)) == [0, 1]
    one_row = _judge_input(tmp_path, SOURCES[:1])
    across_judges = tmp_path / "judges-verdicts.jsonl"
    judges = ("--judge", "u", "fair", "--judge", "u", "first")
    cli.main(["judge", *judges, *workers, "--verdicts", str(across_judges), str(one_row)])
    assert _rows(across_judges)[0]["verdicts"] == {"fair": ["A", "B"], "first": ["A", "A"]}


def test_judge_limits_each_group_to_its_first_sources(server: FakeServer, tmp_path: Path) -> None:
    server.respond = _judge_answers
    row: dict[str, object] = {"rewrite": "CANDIDATE", "reference": "REF"}
    rows = [
        row | {"kind": "k", "n": n, "source": f"Source {i}."}
        for i in range(3)
        for n in (1, 2)
        if (n, i) != (2, 2)
    ]  # group (k, 1) has sources 0, 1, 2 and group (k, 2) has sources 0, 1, interleaved
    rewrites = _write_jsonl(tmp_path / "rows.jsonl", rows)
    verdicts = tmp_path / "verdicts.jsonl"
    args = ["judge", "--judge", "u", "fair", "--verdicts", str(verdicts), str(rewrites)]
    cli.main([*args, "--limit-per-group", "1"])
    assert sorted((r["n"], r["source"]) for r in _rows(verdicts)) == [
        (1, "Source 0."),
        (2, "Source 0."),
    ]
    cli.main([*args, "--limit-per-group", "2"])  # a larger limit resumes and adds sources
    assert sorted(r["row"] for r in _rows(verdicts)) == [0, 1, 2, 3]


def test_judge_rejects_unsafe_arguments(server: FakeServer, tmp_path: Path) -> None:
    del server
    with pytest.raises(SystemExit, match="distinct MODEL"):
        _judge(tmp_path, ("same", "same"))
    with pytest.raises(SystemExit, match="overwrite the input"):
        _judge(tmp_path, ("fair",), verdicts=tmp_path / "rows.jsonl")
    with pytest.raises(SystemExit, match="or --queue"):
        cli.main(["judge", "--judge", "u", "fair", "--verdicts", str(tmp_path / "v.jsonl")])
    rewrites = _judge_input(tmp_path, SOURCES)
    for model, body, error in (("other", "{}", "no --judge names"), ("fair", "[1]", "JSON object")):
        with pytest.raises(SystemExit, match=error):
            cli.main(
                [
                    *("judge", "--judge", "u", "fair", "--judge-extra-body", model, body),
                    *("--verdicts", str(tmp_path / "v.jsonl"), str(rewrites)),
                ]
            )


def test_judge_drains_on_request_and_resumes_adaptively(server: FakeServer, tmp_path: Path) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    def drain_on_second_call(model: str, prompt: str) -> str:
        if len(server.requests) == 2:  # row 0 in order B: this call is in flight and finishes
            with urlopen(Request(f"http://127.0.0.1:{port}/drain", data=b"{}"), timeout=5):
                pass
        return _judge_answers(model, prompt)

    server.respond = drain_on_second_call
    rewrites = _judge_input(tmp_path, SOURCES)
    verdicts = tmp_path / "verdicts.jsonl"
    args = ["judge", "--judge", "u", "fair", "--verdicts", str(verdicts), str(rewrites)]
    with pytest.raises(SystemExit) as drained:
        cli.main([*args, "--workers", "1", "--control-port", str(port)])
    assert drained.value.code == throttle.DRAINED
    assert [r["row"] for r in _rows(verdicts)] == [0]
    assert len(server.requests) == 2  # row 1 never started
    server.respond = _judge_answers
    cli.main([*args, "--workers", "4", "--adaptive", "--initial", "2"])
    assert sorted(r["row"] for r in _rows(verdicts)) == [0, 1]


def test_judge_runs_a_queue_in_one_process(
    server: FakeServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def flaky(model: str, prompt: str) -> str:
        if "FLAKY" in prompt:
            raise http.ConnectError("not a socket")
        return _judge_answers(model, prompt)

    server.respond = flaky
    inputs = {}
    for name, rewrite in (("old", "CANDIDATE"), ("few", "CANDIDATE"), ("ease", "CANDIDATE")):
        rows = [
            {"kind": "k", "n": 4, "source": s, "rewrite": rewrite, "reference": "REF"}
            for s in SOURCES
        ]
        inputs[name] = _write_jsonl(tmp_path / f"{name}.jsonl", rows)
    flaky_rows = [{"kind": "k", "n": 4, "source": SOURCES[0], "rewrite": "FLAKY", "reference": "R"}]
    inputs["flaky"] = _write_jsonl(tmp_path / "flaky.jsonl", flaky_rows)
    out = {name: str(tmp_path / f"{name}.verdicts.jsonl") for name in inputs}
    options = {"few": "--limit-per-group 1", "ease": "--criterion simplicity"}
    queue = tmp_path / "queue.txt"
    queue.write_text(
        "".join(f"{path}\t{out[n]}\t{options.get(n, '')}\n" for n, path in inputs.items()),
        encoding="utf-8",
    )
    done = tmp_path / "done.txt"
    done.write_text(out["old"] + "\n", encoding="utf-8")
    args = ["judge", "--judge", "u", "fair", "--queue", str(queue), "--done", str(done)]
    with pytest.raises(SystemExit, match="1 judge calls failed"):
        cli.main([*args, "--workers", "3"])
    assert not Path(out["old"]).exists()  # listed as done: skipped
    assert len(_rows(Path(out["few"]))) == 1
    assert len(_rows(Path(out["ease"]))) == 2
    settings = Path(out["ease"] + ".settings.json").read_text(encoding="utf-8")
    assert json.loads(settings)["criterion"] == "simplicity"
    assert done.read_text(encoding="utf-8").splitlines()[0] == out["old"]
    assert sorted(done.read_text(encoding="utf-8").splitlines()[1:]) == sorted(
        [out["few"], out["ease"]]
    )
    assert len(capsys.readouterr().out.splitlines()) == 2  # one panel summary per finished file
    server.respond = _judge_answers
    server.requests.clear()
    cli.main(args)
    assert len(server.requests) == 2  # only the flaky file's row, in both orders
    assert done.read_text(encoding="utf-8").splitlines()[-1] == out["flaky"]
