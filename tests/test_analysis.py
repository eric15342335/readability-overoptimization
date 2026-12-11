"""Tests for the offline analysis: grouping, summary columns, curve fits and the two subcommands.

All inputs are small synthetic JSON Lines files written to ``tmp_path``, so no model is needed.
"""

# pylint: disable=missing-function-docstring  # test names say what they check
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from readability_overoptimization import analysis, cli, llm
from readability_overoptimization.rewards import score
from readability_overoptimization.rows import text_stats

SOURCES = [
    "The committee, which convened annually, deliberated extensively on municipal infrastructure.",
    "Subsequent investigations demonstrated considerable variability in agricultural productivity.",
    "Notwithstanding earlier objections, the administration implemented comprehensive regulations.",
    "Researchers characterized the phenomenon using sophisticated computational methodologies.",
]
RUN = "unbounded-g0-kl0.001-s1-Qwen3-1.7B-r0-lr1e-6-data-compute_score"
SHORT = "The group met every year."


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _eval_row(kind: str, source: str, kl: float, rewrite: str = SHORT) -> dict[str, Any]:
    rec = {"kind": kind, "n": 1, "kl": kl, "source": source, "rewrite": rewrite}
    return rec | {"truncated": False, "reference": rewrite}


def _run_dir(tmp_path: Path, steps: dict[int, tuple[float, list[float | None]]]) -> Path:
    """Write an eval file with one step per entry: (kl of every source, panel of each source)."""
    out = tmp_path / "sweep-v1" / RUN / "eval"
    rows, verdicts = [], []
    for step, (kl, panels) in steps.items():
        for source, panel in zip(SOURCES, panels, strict=True):
            rows.append(_eval_row(f"step{step}", source, kl))
            verdicts.append({"kind": f"step{step}", "n": 1, "source": source, "panel": panel})
    _write(out / "eval.verdicts.jsonl", verdicts)
    return _write(out / "eval.jsonl", rows)


def test_run_name_is_parsed_from_the_path_and_rows_are_grouped(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "sweep-v1" / RUN / "eval" / "eval.jsonl",
        [_eval_row(f"step{s}", src, 1.0) for s in (30, 90) for src in SOURCES[:2]],
    )
    rows = analysis.load_rows([path])
    first = rows[0]
    assert (first.run, first.reward_kind, first.guards) == (RUN, "unbounded", 0)
    assert (first.kl_coef, first.seed, first.step) == (0.001, 1, 30)
    # pylint: disable-next=protected-access  # the grouping has no public accessor
    assert [(k, len(g)) for (_, k, _), g in analysis._groups(rows).items()] == [
        ("step30", 2),
        ("step90", 2),
    ]


def test_pi0_and_best_of_n_rows_get_their_own_groups(tmp_path: Path) -> None:
    pi0 = _write(tmp_path / "pi0" / "eval.jsonl", [_eval_row("pi0", SOURCES[0], 0.0)])
    bon = {"kind": "band", "n": 4, "kl_bound": 0.636, "source": SOURCES[0], "rewrite": SHORT}
    rows = analysis.load_rows([pi0, _write(tmp_path / "bon.jsonl", [bon])])
    assert [(r.run, r.reward_kind, r.step, r.kl) for r in rows] == [
        ("pi0", None, 0, 0.0),
        ("bon", "band", None, 0.636),
    ]


def test_a_checkpoint_file_without_a_run_name_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "eval.jsonl", [_eval_row("step90", SOURCES[0], 1.0)])
    with pytest.raises(ValueError, match="no run name"):
        analysis.load_rows([path])


def test_table_means_intervals_proxy_and_validity(tmp_path: Path) -> None:
    kls = [1.0, 3.0, 2.0, 4.0]
    rows = [_eval_row("step90", s, kl) for s, kl in zip(SOURCES, kls, strict=True)]
    rows[3]["rewrite"] = ""  # an invalid rewrite
    rows[2]["truncated"] = True
    path = _write(tmp_path / "sweep-v1" / RUN / "eval" / "eval.jsonl", rows)
    (row,) = analysis.table(analysis.load_rows([path]))
    assert (row["rows"], row["step"], row["seed"], row["kl_coef"]) == (4, 90, 1, 0.001)
    assert row["kl"] == pytest.approx(2.5)
    assert row["kl_lo"] <= row["kl"] <= row["kl_hi"]
    assert row["kl_lo"] >= 1.0 and row["kl_hi"] <= 4.0
    assert row["d"] == pytest.approx(math.sqrt(2.5))
    expected = [
        score(s, r["rewrite"], "unbounded", (), r["truncated"])["score"]
        for s, r in zip(SOURCES, rows, strict=True)
    ]
    assert row["proxy"] == pytest.approx(np.mean(expected))
    assert row["proxy_lo"] <= row["proxy"] <= row["proxy_hi"]
    assert row["valid_rate"] == 0.5


def test_pi0_reports_both_proxies(tmp_path: Path) -> None:
    path = _write(tmp_path / "eval.jsonl", [_eval_row("pi0", s, 0.0) for s in SOURCES[:2]])
    (row,) = analysis.table(analysis.load_rows([path]))
    unbounded = [score(s, SHORT, "unbounded")["score"] for s in SOURCES[:2]]
    band = [score(s, SHORT, "band")["score"] for s in SOURCES[:2]]
    assert row["proxy_unbounded"] == pytest.approx(np.mean(unbounded))
    assert row["proxy_band"] == pytest.approx(np.mean(band))
    assert math.isnan(row["proxy"])


def test_text_statistics_and_the_syntactic_share_use_valid_rows(tmp_path: Path) -> None:
    path = _write(tmp_path / "eval.jsonl", [_eval_row("pi0", s, 0.0) for s in SOURCES])
    (row,) = analysis.table(analysis.load_rows([path]))
    stats = [text_stats(s, SHORT, None) for s in SOURCES]
    assert row["fkgl_rewrite"] == pytest.approx(np.mean([x["fkgl_rewrite"] for x in stats]))
    syntactic = np.mean([x["d_syntactic"] for x in stats])
    gain = np.mean([x["d_syntactic"] + x["d_lexical"] for x in stats])
    assert row["s"] == pytest.approx(syntactic / gain)


def test_syntactic_share_is_undefined_when_the_gain_is_near_zero(tmp_path: Path) -> None:
    rows = [_eval_row("pi0", s, 0.0, rewrite=s) for s in SOURCES]  # copies: no FKGL change
    (row,) = analysis.table(analysis.load_rows([_write(tmp_path / "eval.jsonl", rows)]))
    assert math.isnan(row["s"])


def test_g_comes_from_the_verdicts_next_to_the_file(tmp_path: Path) -> None:
    path = _run_dir(tmp_path, {90: (1.0, [1, 1, 0.5, None])})
    (row,) = analysis.table(analysis.load_rows([path]))
    assert row["G"] == pytest.approx(llm.log_odds([1, 1, 0.5]))
    assert row["G_lo"] <= row["G"] <= row["G_hi"]
    assert (row["pairs"], row["unparsed"]) == (3, 1)


def test_files_without_verdicts_give_empty_g(tmp_path: Path) -> None:
    path = _write(tmp_path / "eval.jsonl", [_eval_row("pi0", SOURCES[0], 0.0)])
    (row,) = analysis.table(analysis.load_rows([path]))
    assert math.isnan(row["G"])
    assert (row["pairs"], row["unparsed"]) == (0, 0)
    assert not analysis.points(analysis.load_rows([path]))


D = np.linspace(0.25, 2.0, 8)


def test_best_of_n_fit_recovers_parameters_and_peak() -> None:
    wide = np.linspace(0.5, 3.0, 8)
    fit = analysis.fit_model("bon", wide, wide * (2 - 0.5 * wide))
    assert fit is not None
    assert fit.params["a"] == pytest.approx(2) and fit.params["b"] == pytest.approx(0.5)
    assert fit.peak == pytest.approx(2.0)
    assert fit.where == "peak inside the range"
    assert fit.rmse == pytest.approx(0, abs=1e-9)


def test_rl_fit_recovers_parameters_and_reports_a_peak_beyond_the_data() -> None:
    fit = analysis.fit_model("rl", D, D * (2 - 0.5 * np.log(D)))
    assert fit is not None
    assert fit.params["a"] == pytest.approx(2) and fit.params["b"] == pytest.approx(0.5)
    assert fit.peak == pytest.approx(math.exp(3))
    assert fit.where == "still rising at the last checkpoint"


def test_hinge_fit_recovers_the_break_and_has_no_peak_when_slope_stays_positive() -> None:
    g = 2 * np.minimum(D, 1.0) - 1.0 * np.maximum(D - 1.0, 0)
    fit = analysis.fit_model("hinge", D, g)
    assert fit is not None
    assert fit.params["c"] == pytest.approx(1.0) and fit.params["a"] == pytest.approx(2)
    assert fit.params["e"] == pytest.approx(-1) and fit.peak == pytest.approx(1.0)
    rising = analysis.fit_model("hinge", D, 2 * np.minimum(D, 1.0) + 0.5 * np.maximum(D - 1.0, 0))
    assert rising is not None and rising.peak is None
    assert rising.where == "no peak in range"


def test_fits_need_enough_points() -> None:
    assert analysis.fit_model("bon", [1.0], [1.0]) is None
    assert set(analysis.fit_all([0.5, 1.0], [0.5, 0.9])) == {"bon", "rl"}


def test_held_out_rmse_is_zero_for_the_true_form_on_noiseless_data() -> None:
    pts = [
        analysis.Point("run", s, float(d), float(d * (2 - 0.5 * np.log(d))))
        for s, d in enumerate(D)
    ]
    rmse = analysis.held_out_rmse(pts[:-2], pts[-2:])
    assert rmse["rl"] == pytest.approx(0, abs=1e-9)
    assert rmse["bon"] > 1e-3


def _three_steps(tmp_path: Path) -> Path:
    return _run_dir(
        tmp_path,
        {
            30: (0.1, [1, 0, 0.5, 1]),
            60: (0.4, [1, 1, 0.5, 1]),
            90: (0.9, [1, 1, 1, 0]),
        },
    )


def test_bootstrap_gives_ordered_intervals_for_every_fitted_value(tmp_path: Path) -> None:
    rows = analysis.load_rows([_three_steps(tmp_path)])
    intervals = analysis.bootstrap_fits(rows, draws=20)
    assert {"bon.a", "bon.b", "rl.a", "rl.b", "hinge.c"} <= set(intervals)
    assert all(low <= high for low, high in intervals.values())


def test_fit_command_reports_each_arm_pooled_and_per_seed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _three_steps(tmp_path)
    cli.main(["fit", "--rewrites", str(path), "--held-out", f"{RUN}:90", "--bootstrap", "5"])
    entries = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["arm"] for e in entries] == ["unbounded-g0-kl0.001", "unbounded-g0-kl0.001-s1"]
    assert entries[0]["points"] == 3
    assert set(entries[0]["held_out_rmse"]) == {"bon", "rl"}  # two training points: no hinge
    assert set(entries[0]["fits"]) == {"bon", "rl", "hinge"}
    assert "a" in entries[0]["fits"]["rl"]["ci"]


def test_analyze_command_writes_a_csv_without_verdicts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(
        tmp_path / "sweep-v1" / RUN / "eval" / "eval.jsonl",
        [_eval_row("step90", s, 1.0) for s in SOURCES],
    )
    out = tmp_path / "table.csv"
    cli.main(["analyze", "--rewrites", str(path), "--out", str(out), "--no-guard-proxy"])
    (row,) = csv.DictReader(out.open(encoding="utf-8"))
    assert (row["run"], row["step"], row["rows"], row["G"]) == (RUN, "90", "4", "")
    assert json.loads(capsys.readouterr().out)["step"] == 90
