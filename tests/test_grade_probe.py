"""Test the grade-following probe end to end against the fake OpenAI-compatible server."""

# pylint: disable=missing-function-docstring  # test names say what they check
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fakes import FakeServer

SCRIPT = Path(__file__).parents[1] / "scripts" / "grade_probe.py"
_SPEC = importlib.util.spec_from_file_location("grade_probe", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
gp: Any = importlib.util.module_from_spec(_SPEC)
sys.modules["grade_probe"] = gp
_SPEC.loader.exec_module(gp)


def _answer(_model: str, prompt: str) -> str:
    if "grade 12" in prompt:
        return "Photosynthesis transforms electromagnetic radiation into chemical energy."
    if "grade" in prompt:
        return "Plants use light to make food. They need water too."
    return "<think>hm</think>"  # an ungraded answer with a leftover reasoning block is invalid


def test_run_resumes_and_summary_reports_each_condition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeServer(respond=_answer)
    monkeypatch.setattr(gp.llm, "client", lambda *_a, **_k: fake.client())
    questions = tmp_path / "q.jsonl"
    questions.write_text('{"id": "a", "question": "Q1?"}\n{"id": "b", "question": "Q2?"}\n')
    out = tmp_path / "probe.jsonl"
    argv = ["run", "--base-url", "x", "--model", "m", "--label", "qwen"]
    argv += ["--questions", str(questions), "--out", str(out), "--workers", "2"]
    gp.main(argv)
    gp.main(argv)  # every (label, id, condition) is already there, so nothing is asked again
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == len(fake.requests) == 10
    assert fake.requests[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert fake.requests[0]["max_tokens"] == 1024 and fake.requests[0]["temperature"] == 0

    table = gp.summary(gp.argparse.Namespace(inputs=[out], csv=tmp_path / "s.csv"))
    by_cond = {t["condition"]: t for t in table}
    assert list(by_cond) == ["none", "6", "8", "10", "12"]
    assert by_cond["none"]["invalid"] == 1.0 and by_cond["6"]["invalid"] == 0.0
    assert by_cond["12"]["fkgl"] > 12 > by_cond["6"]["fkgl"]
    assert by_cond["6"]["mae"] == pytest.approx(abs(by_cond["6"]["fkgl"] - 6))
    assert by_cond["6"]["slope"] > 0
    assert (tmp_path / "s.csv").read_text().startswith("label,condition,n,slope,fkgl,")
