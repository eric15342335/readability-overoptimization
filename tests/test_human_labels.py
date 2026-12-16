"""Tests for the human-label export and scoring script, on a small fake pool of judged pairs.

The script lives in ``scripts/``, which is not a package, so the tests load it from its path.
"""

# pylint: disable=missing-function-docstring
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "human_labels.py"
_SPEC = importlib.util.spec_from_file_location("human_labels", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
hl: Any = importlib.util.module_from_spec(_SPEC)
sys.modules["human_labels"] = hl
_SPEC.loader.exec_module(hl)

QUOTAS = {"early": 3, "peak": 3, "middle": 3, "late": 3}
RETEST_QUOTAS = {"early": 1, "peak": 1, "middle": 1, "late": 1}
PANELS = (1.0, 0.5, 0.0)
# The judge letters behind each panel verdict: the trained rewrite shown as A, then as B.
LETTERS: dict[float | None, tuple[str | None, str | None]] = {
    1.0: ("A", "B"),
    0.5: ("A", "A"),
    0.0: ("B", "A"),
    None: (None, "A"),
}
N_SOURCES = 15
QWEN_ROWS = 2 * N_SOURCES


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _fake_pool(folder: Path) -> Path:
    """Write two fake judged test files; the verdict lines are written in reverse row order."""
    folder.mkdir()
    verdicts_a: list[dict[str, Any]] = []
    for name, middle in (("test-main-a-s1", "step60"), ("test-main-b-s1", "step100")):
        rows: list[dict[str, Any]] = []
        verdicts: list[dict[str, Any]] = []
        for kind in ("step10", "step30", middle, "step300"):
            for i in range(N_SOURCES):
                row = len(rows)
                rewrite = "" if i == 0 else f"trained {name} {kind} {i}"
                rows.append(
                    {
                        "kind": kind,
                        "n": 1,
                        "source": f"source {i}",
                        "rewrite": rewrite,
                        "reference": f"reference {name} {kind} {i}",
                        "truncated": False,
                    }
                )
                panel = None if i == 1 else PANELS[(i + row) % 3]
                verdicts.append(
                    {"row": row, "kind": kind, "panel": panel, "verdicts": {"j": LETTERS[panel]}}
                )
        _write(folder / f"{name}.jsonl", rows)
        verdicts_a = verdicts if name == "test-main-a-s1" else verdicts_a
        _write(folder / f"{name}.verdicts.jsonl", verdicts[::-1])
    # Qwen has judged only the first two stages of one file, and its last line is torn.
    qwen = folder / "test-main-a-s1.qwen.verdicts.jsonl"
    _write(qwen, [v for v in verdicts_a if v["row"] < QWEN_ROWS])
    with qwen.open("a", encoding="utf-8") as f:
        f.write('{"row": 99')
    return folder


def _export(tmp_path: Path) -> tuple[Path, Path]:
    pool = _fake_pool(tmp_path / "pool")
    out = tmp_path / "out"
    hl.write_export(pool, out, 7, quotas=QUOTAS, retest_quotas=RETEST_QUOTAS)
    return pool, out


def _key(out: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = hl.read_key(out / "key.jsonl")
    return result


def test_the_key_undoes_the_side_shuffle_and_the_tasks_stay_blind(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    tasks = json.loads((out / "tasks.json").read_text(encoding="utf-8"))
    key = _key(out)
    assert len(tasks) == sum(QUOTAS.values())
    for task in tasks:
        assert list(task) == ["data"]
        assert set(task["data"]) == {"id", "original", "a", "b"}
        row = key[task["data"]["id"]]
        lines = (pool / row["file"]).read_text(encoding="utf-8").splitlines()
        original = json.loads(lines[row["row"]])
        trained, reference = (
            (task["data"]["a"], task["data"]["b"])
            if row["trained_side"] == "A"
            else (task["data"]["b"], task["data"]["a"])
        )
        assert (trained, reference) == (original["rewrite"], original["reference"])
        assert original["source"] == task["data"]["original"]
        assert original["rewrite"]
    sources = [t["data"]["original"] for t in tasks]
    assert len(set(sources)) == len(sources)
    assert sorted(key[t["data"]["id"]]["stage"] for t in tasks).count("middle") == 3
    assert (out / "config.xml").read_text(encoding="utf-8").startswith("<View>")


def test_retest_items_swap_the_sides_and_point_to_their_originals(tmp_path: Path) -> None:
    _, out = _export(tmp_path)
    retest = json.loads((out / "retest.json").read_text(encoding="utf-8"))
    tasks = {t["data"]["id"]: t["data"] for t in json.loads((out / "tasks.json").read_text())}
    key = _key(out)
    assert len(retest) == sum(RETEST_QUOTAS.values())
    assert {key[t["data"]["id"]]["stage"] for t in retest} == set(QUOTAS)
    for task in retest:
        row = key[task["data"]["id"]]
        original = tasks[row["retest_of"]]
        assert task["data"]["id"] not in tasks
        assert row["trained_side"] != key[row["retest_of"]]["trained_side"]
        assert (task["data"]["a"], task["data"]["b"]) == (original["b"], original["a"])


def test_the_export_refuses_to_overwrite_the_key(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    with pytest.raises(SystemExit):
        hl.write_export(pool, out, 7, quotas=QUOTAS, retest_quotas=RETEST_QUOTAS)


def test_kappa_is_one_for_perfect_agreement_and_matches_a_hand_computed_table() -> None:
    labels = np.array([0, 1, 2, 0, 2, 1])
    assert hl.cohen_kappa(labels, labels) == pytest.approx(1.0)
    assert hl.cohen_kappa(labels, labels, linear=True) == pytest.approx(1.0)
    # Rows are the first rater and columns the second rater: n = 50, observed agreement 0.7,
    # expected agreement 0.382, so kappa = 0.318 / 0.618 = 53 / 103. The linear-weighted
    # kappa is 1 - 0.16 / 0.392 = 29 / 49.
    table = [[20, 5, 0], [3, 10, 2], [1, 4, 5]]
    first = np.array([i for i in range(3) for j in range(3) for _ in range(table[i][j])])
    second = np.array([j for i in range(3) for j in range(3) for _ in range(table[i][j])])
    assert hl.cohen_kappa(first, second) == pytest.approx(53 / 103)
    assert hl.cohen_kappa(first, second, linear=True) == pytest.approx(29 / 49)
    assert math.isnan(hl.cohen_kappa(np.zeros(4, dtype=int), np.zeros(4, dtype=int)))


def test_the_human_win_share_counts_a_tie_as_half_a_win_per_stage() -> None:
    human = ["trained", "tie", "reference", "tie"]
    stages = ["early", "early", "late", "late"]
    flags = [(False, False)] * 4
    rows = hl.compute_scores(human, ["tie"] * 4, stages, [1.0] * 4, flags)
    value = {(r["metric"], r["group"]): r["value"] for r in rows}
    assert value[("human_win_share_trained", "early")] == pytest.approx(0.75)
    assert value[("human_win_share_trained", "late")] == pytest.approx(0.25)
    assert value[("human_win_share_trained", "all")] == pytest.approx(0.5)
    assert math.isnan(value[("human_win_share_trained", "peak")])


def test_the_speed_split_puts_the_labels_in_the_order_they_were_made() -> None:
    # The key lists h0 to h5 and the labels were made in reverse, so h5 to h2 are the first 4.
    # h5 and h4 are marked on their trained side, which is B for h4.
    rows = [{"id": f"h{i}", "trained_side": "B" if i == 4 else "A"} for i in range(6)]
    answers = [("B", 20.0), ("B", 10.0), ("Tie", 70.0), ("B", 60.0), ("A", 50.0), ("A", 40.0)]
    labels = {
        f"h{i}": hl.Label(pref, i == 5, i == 4, seconds, f"2026-12-1{9 - i}T08:00:00Z")
        for i, (pref, seconds) in enumerate(answers)
    }
    value = {
        (r["metric"], r["group"]): (r["n"], r["value"]) for r in hl.speed_rows(labels, rows, 4)
    }
    assert value[("median_seconds", "first_4")] == (4, pytest.approx(55.0))
    assert value[("median_seconds", "after_4")] == (2, pytest.approx(15.0))
    assert [value[("answers", f"first_4,{p}")][1] for p in ("A", "B", "Tie")] == [2, 1, 1]
    assert [value[("answers", f"after_4,{p}")][1] for p in ("A", "B", "Tie")] == [0, 2, 0]
    assert value[("fact_wrong_share_trained", "first_4")] == (4, pytest.approx(0.5))
    assert value[("fact_wrong_share_trained", "after_4")] == (2, pytest.approx(0.0))
    # Marks 2 of 4 against 0 of 2: the tables as unlikely or less have 2 (6/15) or 0 (1/15) first.
    p_value = value[("fact_wrong_trained_fisher_p", "first_4-vs-after_4")]
    assert p_value == (6, pytest.approx(7 / 15))


def _annotation(pref: str, facts: tuple[str, ...] = ()) -> dict[str, Any]:
    result = [{"from_name": "pref", "to_name": "source", "value": {"choices": [pref]}}]
    for name in facts:
        result.append({"from_name": name, "to_name": name[-1], "value": {"choices": ["x"]}})
    return {"id": 1, "was_cancelled": False, "updated_at": "2026-12-08T10:00:00", "result": result}


def _answer(row: dict[str, Any], agree: bool) -> str:
    """Return the A, B or Tie answer that agrees (or not) with the GLM class of a key row."""
    other = "B" if row["trained_side"] == "A" else "A"
    wanted: dict[str, str] = {"trained": row["trained_side"], "reference": other, "tie": "Tie"}
    if agree:
        return wanted[row["glm_class"]]
    return wanted["tie" if row["glm_class"] != "tie" else "trained"]


def test_score_reports_the_expected_agreement_on_a_fake_label_studio_export(
    tmp_path: Path,
) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    wrong = main[0]
    cancelled = {"id": 2, "was_cancelled": True, "updated_at": "2026-12-09", "result": []}
    export = [
        {
            "data": {"id": i},
            "annotations": [_annotation(_answer(key[i], i != wrong), ("fact_a",)), cancelled],
        }
        for i in main
    ]
    retest = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(row, row["retest_of"] != wrong))]}
        for i, row in key.items()
        if "retest_of" in row
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    (out / "retest-export.json").write_text(json.dumps(retest), encoding="utf-8")
    rows = hl.score_labels(out / "export.json", out / "key.jsonl", pool, out / "retest-export.json")
    value = {(r["metric"], r["group"]): r["value"] for r in rows}
    n = len(main)
    assert value[("agreement", "all")] == pytest.approx((n - 1) / n)
    assert value[("retest_agreement", "retest")] == pytest.approx(1.0)
    confusion = sum(v for (m, _), v in value.items() if m == "confusion")
    assert confusion == n
    trained_share = value[("fact_wrong_share_trained", "all")]
    reference_share = value[("fact_wrong_share_reference", "all")]
    assert trained_share + reference_share == pytest.approx(1.0)


def test_the_retest_kappa_gets_a_bootstrap_interval_over_the_retest_pairs(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    retested = [i for i, row in key.items() if "retest_of" in row]
    export = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], True))]} for i in main
    ]
    retest = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], i != retested[0]))]}
        for i in retested
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    (out / "retest-export.json").write_text(json.dumps(retest), encoding="utf-8")
    rows = hl.score_labels(out / "export.json", out / "key.jsonl", pool, out / "retest-export.json")
    row = next(r for r in rows if r["metric"] == "retest_kappa")
    assert row["n"] == len(retested)
    assert row["ci_low"] <= row["value"] <= row["ci_high"]
    assert row["ci_low"] < row["ci_high"]


def test_score_reports_the_median_seconds_per_retest_answer(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    retested = [i for i, row in key.items() if "retest_of" in row]
    export = [
        {"data": {"id": i}, "annotations": [_timed(_answer(key[i], True), 60.0)]} for i in main
    ]
    # The 4 retest answers take 2, 4, 6 and 8 seconds, so their median is 5.
    retest = [
        {"data": {"id": i}, "annotations": [_timed(_answer(key[i], True), 2.0 * n)]}
        for n, i in enumerate(retested, 1)
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    (out / "retest-export.json").write_text(json.dumps(retest), encoding="utf-8")
    rows = hl.score_labels(
        out / "export.json", out / "key.jsonl", pool, out / "retest-export.json", drop=_no_drop
    )
    value = {(r["metric"], r["group"]): (r["n"], r["value"]) for r in rows}
    assert value[("median_seconds", "retest")] == (4, pytest.approx(5.0))


def test_score_refuses_a_partial_export(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    export = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], True))]} for i in main[1:]
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    with pytest.raises(SystemExit, match="1 main items have no saved label"):
        hl.score_labels(out / "export.json", out / "key.jsonl", pool)


def test_score_stops_when_the_key_disagrees_with_the_verdict_files(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    lines = (out / "key.jsonl").read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["glm_class"] = "tie" if row["glm_class"] != "tie" else "trained"
    lines[0] = json.dumps(row)
    (out / "key.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "export.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="the key says"):
        hl.score_labels(out / "export.json", out / "key.jsonl", pool)


def test_the_entity_check_flags_a_source_entity_that_the_rewrite_drops() -> None:
    source = "Alice Smith flew from Paris to London in May."
    assert hl.entity_drop(source, "Alice Smith flew to London in May.")
    assert not hl.entity_drop(source, "In May, Alice Smith flew from Paris to London.")


def test_the_fact_audit_compares_ticks_with_entity_drops_per_side_and_pooled() -> None:
    # Columns are the trained and the reference rewrite of each of four items.
    ticks = np.array([[True, False], [True, False], [False, True], [False, False]])
    drops = np.array([[True, False], [False, False], [True, True], [False, False]])
    rows = hl.fact_audit_rows(ticks, drops, seed=1)
    value = {(r["metric"], r["group"]): (r["n"], r["value"]) for r in rows}
    assert value[("fact_tick_rate_entity_drop", "trained")] == (2, pytest.approx(0.5))
    assert value[("fact_tick_rate_no_entity_drop", "trained")] == (2, pytest.approx(0.5))
    assert value[("fact_ticks_without_entity_drop", "trained")] == (2, pytest.approx(0.5))
    assert value[("fact_tick_rate_entity_drop", "all")] == (3, pytest.approx(2 / 3))
    assert value[("fact_ticks_without_entity_drop", "all")] == (3, pytest.approx(1 / 3))
    # Pooled 2 x 2 table: 2 tick-and-drop, 1 tick only, 1 drop only, 4 neither, so
    # observed agreement 6/8, chance agreement 34/64 and kappa = 7/15.
    assert value[("fact_entity_kappa", "all")] == (8, pytest.approx(7 / 15))
    assert [r["group"] for r in hl.fact_audit_rows(ticks, drops, 1, sides=())] == ["all"] * 4


def test_score_audits_the_fact_boxes_with_the_given_drop_check(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    export = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], True), ("fact_a",))]}
        for i in main
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")

    def drop(_source: str, rewrite: str) -> bool:
        return rewrite.startswith("trained")

    rows = hl.score_labels(out / "export.json", out / "key.jsonl", pool, drop=drop)
    value = {(r["metric"], r["group"]): (r["n"], r["value"]) for r in rows}
    on_a = sum(key[i]["trained_side"] == "A" for i in main) / len(main)
    assert value[("fact_tick_rate_entity_drop", "trained")] == (len(main), pytest.approx(on_a))
    n, rate = value[("fact_tick_rate_entity_drop", "reference")]
    assert n == 0 and math.isnan(rate)


def _timed(pref: str, seconds: float, facts: tuple[str, ...] = ()) -> dict[str, Any]:
    return _annotation(pref, facts) | {"lead_time": seconds}


def test_prelim_reports_time_side_bias_ties_and_fact_boxes_without_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prefs = ["A"] * 6 + ["B"] * 2 + ["Tie"] * 2
    seconds = [4.0, 6.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    tasks = [
        {"data": {"id": f"h{i}", "original": "Paris", "a": f"drop {i}", "b": "Paris"}}
        for i in range(10)
    ]
    export = [
        {"data": t["data"], "annotations": [_timed(p, s, ("fact_a",) if i < 3 else ())]}
        for i, (t, p, s) in enumerate(zip(tasks, prefs, seconds, strict=True))
    ]
    (tmp_path / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    (tmp_path / "export.json").write_text(json.dumps(export[:9]), encoding="utf-8")
    labels = hl.read_labels(tmp_path / "export.json")
    assert labels["h0"].lead_time == pytest.approx(4.0)

    def drop(_source: str, rewrite: str) -> bool:
        return rewrite.startswith("drop")

    rows = hl.prelim_rows(labels, hl.read_tasks(tmp_path / "tasks.json"), seed=1, drop=drop)
    value = {(r["metric"], r["group"]): r for r in rows}
    assert value[("labelled_items", "prelim")]["value"] == 9
    assert value[("median_seconds", "prelim")]["value"] == pytest.approx(50.0)
    assert value[("share_under_10_seconds", "prelim")]["value"] == pytest.approx(2 / 9)
    assert value[("tie_rate", "prelim")]["value"] == pytest.approx(1 / 9)
    side = value[("side_a_share", "non_ties")]
    assert (side["n"], side["value"]) == (8, pytest.approx(6 / 8))
    assert side["ci_low"] < 6 / 8 < side["ci_high"]
    # Two-sided exact binomial test of 6 A out of 8: P = 2 * (28 + 8 + 1) / 256.
    assert value[("side_bias_p_value", "non_ties")]["value"] == pytest.approx(74 / 256)
    assert value[("fact_tick_rate_entity_drop", "all")]["value"] == pytest.approx(3 / 9)
    assert {r["group"] for r in rows if r["metric"].startswith("fact_")} == {"all"}

    out = tmp_path / "prelim.csv"
    argv = ["human_labels.py", "prelim", str(tmp_path / "export.json")]
    argv += ["--tasks", str(tmp_path / "tasks.json"), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    hl.main()
    printed = capsys.readouterr().out
    assert "side_a_share" in printed and "never computed on a partial export" in printed
    assert "glm" not in printed.lower() and out.exists()


def test_order_consistency_counts_pairs_with_both_letters_read() -> None:
    letters = [("A", "B"), ("B", "A"), ("A", "A"), (None, "A"), None]
    value = {r["metric"]: (r["n"], r["value"]) for r in hl.order_rows("glm", letters, seed=1)}
    assert value["order_agreement"] == (3, pytest.approx(2 / 3))
    # Orders coded trained/reference: (T, T), (R, R), (T, R). Observed agreement 6/9, chance
    # agreement 2/9 + 2/9, so kappa = (6/9 - 4/9) / (5/9) = 2/5.
    assert value["order_kappa"] == (3, pytest.approx(2 / 5))
    by_position = {r["metric"]: r["value"] for r in hl.order_rows("glm", [("A", "A")] * 5, 1)}
    assert by_position == {"order_agreement": 0.0, "order_kappa": pytest.approx(0.0)}
    assert hl.order_rows("qwen", [], 1, "retest_pairs")[0]["group"] == "qwen,retest_pairs"


def test_judge_letters_skip_a_missing_file_and_a_torn_tail_but_not_two_judges(
    tmp_path: Path,
) -> None:
    assert not hl.read_judge_letters(tmp_path / "missing.jsonl")
    path = tmp_path / "x.qwen.verdicts.jsonl"
    path.write_text(
        json.dumps({"row": 3, "panel": 1.0, "verdicts": {"q": ["A", "B"]}}) + '\n{"row": 4',
        encoding="utf-8",
    )
    assert hl.read_judge_letters(path) == {3: ("A", "B")}
    path.write_text(json.dumps({"row": 3, "verdicts": {"a": [], "b": []}}), encoding="utf-8")
    with pytest.raises(ValueError, match="2 judges"):
        hl.read_judge_letters(path)


def test_the_rough_ceiling_multiplies_the_two_reliabilities() -> None:
    def rows(retest: float, order: float) -> list[dict[str, Any]]:
        return [
            {"metric": "retest_kappa", "group": "retest", "n": 30, "value": retest},
            {"metric": "order_kappa", "group": "glm", "n": 150, "value": order},
        ]

    (bound,) = hl.ceiling_rows(rows(0.64, 0.81))
    assert (bound["metric"], bound["group"], bound["n"]) == ("kappa_ceiling_rough", "human-glm", 30)
    assert bound["value"] == pytest.approx(0.72)
    assert math.isnan(hl.ceiling_rows(rows(-0.1, 0.81))[0]["value"])
    assert not hl.ceiling_rows(rows(0.64, 0.81)[1:])


def test_score_reports_judge_order_consistency_and_the_ceiling(tmp_path: Path) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    export = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], True))]} for i in main
    ]
    retest = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(row, True))]}
        for i, row in key.items()
        if "retest_of" in row
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    (out / "retest-export.json").write_text(json.dumps(retest), encoding="utf-8")
    rows = hl.score_labels(
        out / "export.json", out / "key.jsonl", pool, out / "retest-export.json", drop=_no_drop
    )
    value = {(r["metric"], r["group"]): (r["n"], r["value"]) for r in rows}
    decided = sum(key[i]["glm_class"] != "tie" for i in main) / len(main)
    assert value[("order_agreement", "glm")] == (len(main), pytest.approx(decided))
    assert value[("order_agreement", "glm,retest_pairs")][0] == sum(RETEST_QUOTAS.values())
    _, retest_kappa = value[("retest_kappa", "retest")]
    _, order_kappa = value[("order_kappa", "glm")]
    expected = math.sqrt(retest_kappa * order_kappa)
    assert value[("kappa_ceiling_rough", "human-glm")][1] == pytest.approx(expected)


def _no_drop(_source: str, _rewrite: str) -> bool:
    return False


def test_score_compares_human_glm_and_qwen_on_the_items_qwen_has_judged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pool, out = _export(tmp_path)
    key = _key(out)
    main = [i for i, row in key.items() if "retest_of" not in row]
    export = [
        {"data": {"id": i}, "annotations": [_annotation(_answer(key[i], True))]} for i in main
    ]
    (out / "export.json").write_text(json.dumps(export), encoding="utf-8")
    rows = hl.score_labels(out / "export.json", out / "key.jsonl", pool, drop=_no_drop)
    value = {(r["metric"], r["group"]): (r["n"], r["value"]) for r in rows}
    judged = [
        i for i in main if key[i]["file"] == "test-main-a-s1.jsonl" and key[i]["row"] < QWEN_ROWS
    ]
    assert 0 < len(judged) < len(main)
    for group in ("human-glm", "human-qwen", "glm-qwen"):
        assert value[("kappa_three_way", group)][0] == len(judged)
    assert value[("order_agreement", "qwen")][0] == len(judged)
    assert f"Qwen verdicts cover {len(judged)} of {len(main)}" in capsys.readouterr().out


def test_the_hint_needs_the_judges_to_agree_far_more_with_each_other_than_with_the_human() -> None:
    def rows(human_glm: float, human_qwen: float, glm_qwen: float) -> list[dict[str, Any]]:
        kappas = {"human-glm": human_glm, "human-qwen": human_qwen, "glm-qwen": glm_qwen}
        return [{"metric": "kappa_three_way", "group": g, "value": v} for g, v in kappas.items()]

    hint = hl.judge_cluster_hint(rows(0.3, 0.35, 0.8))
    assert hint is not None and hint.startswith("Hint, not proof") and "0.35" in hint
    assert hl.judge_cluster_hint(rows(0.3, 0.65, 0.8)) is None
    assert hl.judge_cluster_hint(rows(0.3, 0.35, math.nan)) is None
    assert hl.judge_cluster_hint(rows(math.nan, math.nan, 0.8)) is None
    assert hl.judge_cluster_hint([]) is None


def test_letters_map_to_the_same_classes_as_the_panel() -> None:
    for panel, letters in LETTERS.items():
        expected = None if panel is None else hl.glm_class(panel)
        assert hl.letters_class(letters) == expected
    assert hl.letters_class(None) is None
