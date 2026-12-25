"""Build the small summary files in ``results/summary/`` that the report's numbers and figures use.

The inputs are the PC-side outputs under ``.scratch/`` (git-ignored): the analysis tables and fits,
the cheat-check audit, the human-label agreement figures from ``scripts/human_labels.py score``,
the judge verdict files, the grade-probe answers and the test rewrites. The
raw rewrites and verdict files are in the v1.1 release, not in git; this script turns them into
per-checkpoint or per-condition summaries, so it can run only on a machine that holds ``.scratch/``.

    uv run python scripts/release_summary.py [--out results/summary]

It copies the tables and fits, and computes ``split-criterion.csv``, ``judge-agreement.csv``,
``judge-agreement-summary.csv``, ``probe-medians.csv`` and ``teacher-fkgl.csv``. The probe table
``probe-summary.csv`` comes from ``scripts/grade_probe.py summary`` (see the folder's README.md).
"""

from __future__ import annotations

import argparse
import math
import shutil
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from statistics import fmean, median
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from readability_overoptimization import llm
from readability_overoptimization.analysis import STEP_KIND, log_odds_ci, write_csv
from readability_overoptimization.metrics import Readability
from readability_overoptimization.rewards import is_valid
from readability_overoptimization.rows import _jsonl, _rows_before_torn_tail

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / ".scratch"
TABLES = SCRATCH / "analysis-out"
# Released name -> file in .scratch/analysis-out/ (fit-dev4 is the fit with all four level-2 seeds).
COPIES = {
    **{
        f"table-{name}.csv": f"table-{name}.csv"
        for name in (
            "test",
            "test-clean",
            "test-aijudge",
            "test-dense",
            "dev",
            "dev-clean",
            "dev-aijudge",
            "dev-dense",
            "bon",
        )
    },
    "fit-dev.jsonl": "fit-dev4.jsonl",
    "fit-bon.jsonl": "fit-bon.jsonl",
    "fit-aijudge.jsonl": "fit-aijudge.jsonl",
}
AUDIT = SCRATCH / "framing" / "guard_audit.csv"
HUMAN = SCRATCH / "human-labels" / "agreement.csv"
SPLITS = SCRATCH / "judge-test"
PROBE = SCRATCH / "probe" / "answers"
TESTSET = SCRATCH / "judge-testset"
QWEN = ".qwen.verdicts.jsonl"
CLASSES = (0.0, 0.5, 1.0)  # loss, split, win under the both-orders rule

Row = dict[str, Any]


def score(verdict: Row) -> float:
    """Panel score of one verdict row from its judges' letters (1 win, 0.5 split, 0 loss, NaN)."""
    return llm.panel_vote([llm.win_score(*letters) for letters in verdict["verdicts"].values()])


def copy_tables(out: Path) -> None:
    """Copy the analysis tables, fits, cheat-check audit and human-label agreement unchanged."""
    for name, source in COPIES.items():
        shutil.copyfile(TABLES / source, out / name)
    shutil.copyfile(AUDIT, out / "guard_audit.csv")
    shutil.copyfile(HUMAN, out / "human-agreement.csv")


def split_criterion() -> list[Row]:
    """G per step for the reading-ease-only and facts-only judging of the seed-1 KL-0 runs."""
    rows = []
    for reward in ("unbounded", "band"):
        for criterion in ("simplicity", "faithfulness"):
            by_step: dict[int, list[float]] = defaultdict(list)
            for v in _jsonl(SPLITS / f"{reward}-split.{criterion}.verdicts.jsonl"):
                match = STEP_KIND.fullmatch(v["kind"])
                assert match, v["kind"]
                by_step[int(match[1])].append(score(v))
            for step, scores in sorted(by_step.items()):
                read = [s for s in scores if not math.isnan(s)]
                g, lo, hi = log_odds_ci(read)
                rows.append(
                    {"reward_kind": reward, "criterion": criterion, "step": step}
                    | {"pairs": len(read), "unparsed": len(scores) - len(read)}
                    | {
                        c: sum(s == x for s in read)
                        for c, x in zip(("losses", "splits", "wins"), CLASSES, strict=True)
                    }
                    | {"G": g, "G_lo": lo, "G_hi": hi}
                )
    return rows


def judge_pairs() -> tuple[list[Row], dict[str, Any]]:
    """Test rows judged by both GLM and qwen, with both scores, and the coverage of the qwen run.

    A qwen file still being written may end in a torn line, which is dropped.
    """
    pairs: list[Row] = []
    seen: dict[str, Any] = {"files": [], "qwen_rows": 0, "glm_rows": 0}
    for path in sorted(TESTSET.glob(f"*{QWEN}")):
        qwen = _rows_before_torn_tail(path)[0]
        if not qwen:
            continue
        name = path.relative_to(SCRATCH).as_posix().removesuffix(QWEN)
        glm_path = path.with_name(path.name.replace(QWEN, ".verdicts.jsonl"))
        if not glm_path.exists():  # the GLM teacher's rewrites: qwen only, to avoid self-judging
            continue
        glm = {(v["kind"], v["n"], v["source"]): v for v in _jsonl(glm_path)}
        seen["files"].append(name)
        seen["qwen_rows"] += len(qwen)
        seen["glm_rows"] += len(glm)
        for v in qwen:
            g = glm.get((v["kind"], v["n"], v["source"]))
            if g is not None:
                pairs.append(
                    {"file": name, "kind": v["kind"], "n": v["n"]}
                    | {"glm": score(g)}
                    | {"qwen": score(v)}
                )
    return pairs, seen


def readable(pairs: Iterable[Row]) -> list[Row]:
    """Return the pairs that both judges answered readably."""
    return [p for p in pairs if not (math.isnan(p["glm"]) or math.isnan(p["qwen"]))]


def per_checkpoint(pairs: Iterable[Row]) -> list[Row]:
    """Win rate and G of each judge per (file, kind, n), on rows both judges read."""
    groups: dict[tuple[str, str, int], list[Row]] = defaultdict(list)
    for p in pairs:
        groups[(p["file"], p["kind"], p["n"])].append(p)
    rows = []
    for (file, kind, n), group in groups.items():
        both = readable(group)
        glm, qwen = [p["glm"] for p in both], [p["qwen"] for p in both]
        rows.append(
            {"file": file, "kind": kind, "n": n, "pairs": len(both)}
            | {"win_glm": fmean(glm), "win_qwen": fmean(qwen)}
            | {"G_glm": llm.log_odds(glm), "G_qwen": llm.log_odds(qwen)}
        )
    return rows


def kappas(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Raw agreement, Cohen's kappa and linear-weighted kappa over the classes loss/split/win."""
    counts = np.zeros((3, 3))
    for x, y in zip(a, b, strict=True):
        counts[CLASSES.index(x), CLASSES.index(y)] += 1
    p = counts / counts.sum()
    expected = np.outer(p.sum(axis=1), p.sum(axis=0))
    i = np.arange(3)
    weights = 1 - np.abs(i[:, None] - i[None, :]) / 2
    raw = float(np.trace(p))
    kappa = (raw - np.trace(expected)) / (1 - np.trace(expected))
    agree_w, chance_w = float((weights * p).sum()), float((weights * expected).sum())
    return raw, float(kappa), (agree_w - chance_w) / (1 - chance_w)


def coverage(seen: dict[str, Any], dropped: int) -> str:
    """One sentence on how much of the GLM-judged data the qwen run covers."""
    folders = ", ".join(sorted({f.split("/")[0] for f in seen["files"]}))
    return (
        f"qwen run as of {date.today().isoformat()}: {seen['qwen_rows']} qwen rows of "
        f"{seen['glm_rows']} GLM rows in the {len(seen['files'])} files reached "
        f"({folders}); "
        f"{dropped} matched rows dropped as unreadable by either judge"
    )


def judge_agreement() -> tuple[list[Row], list[Row]]:
    """Per-checkpoint table and one-row summary of GLM vs qwen3.8-flash agreement."""
    pairs, seen = judge_pairs()
    checkpoints = per_checkpoint(pairs)
    both = readable(pairs)
    raw, kappa, weighted = kappas([p["glm"] for p in both], [p["qwen"] for p in both])
    diffs = [c["win_qwen"] - c["win_glm"] for c in checkpoints]
    rho = spearmanr([c["win_glm"] for c in checkpoints], [c["win_qwen"] for c in checkpoints])
    summary = {
        "n_files": len(seen["files"]),
        "n_rows": len(both),
        "n_checkpoints": len(checkpoints),
        "spearman_win_rate": float(rho.statistic),
        "mean_diff_win_rate": fmean(diffs),
        "mean_abs_diff_win_rate": fmean(map(abs, diffs)),
        "max_abs_diff_win_rate": max(map(abs, diffs)),
        "raw_agreement": raw,
        "cohen_kappa": kappa,
        "linear_weighted_kappa": weighted,
        "coverage": coverage(seen, len(pairs) - len(both)),
    }
    return checkpoints, [summary]


def probe_medians() -> list[Row]:
    """Median FKGL of valid grade-probe answers per model label and condition (two decimals)."""
    groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for path in sorted(PROBE.glob("answers-*.jsonl")):
        for r in _jsonl(path):
            groups[(r["label"], r["condition"])].append(r)
    order = ("none", "6", "8", "10", "12")
    rows = []
    for label in sorted({label for label, _ in groups}):
        for condition in order:
            group = groups[(label, condition)]
            fkgl = [r["fkgl"] for r in group if r["valid"]]
            rows.append(
                {"label": label, "condition": condition, "answers": len(group)}
                | {"valid": len(fkgl), "median_fkgl": round(median(fkgl), 2)}
            )
    return rows


def teacher_fkgl() -> list[Row]:
    """Mean FKGL and words over all 300 test rewrites of the GLM teacher and of pi_0.

    ``pi0`` is the pi_0 sample in ``test-pi0.jsonl`` (judged against the fixed reference in the
    pi_0-vs-pi_0 control); ``pi0-reference`` is that fixed pi_0 reference every test row is judged
    against.
    """
    rows = []
    for label, file, column in (
        ("teacher-glm", "test-teacher-glm", "rewrite"),
        ("pi0", "test-pi0", "rewrite"),
        ("pi0-reference", "test-teacher-glm", "reference"),
    ):
        data = list(_jsonl(TESTSET / f"{file}.jsonl"))
        texts = [r[column] for r in data]
        counts = [Readability.of(t) for t in texts]
        rows.append(
            {"rewrites": label, "file": f"{file}.jsonl", "column": column, "rows": len(texts)}
            | {
                "invalid": sum(
                    not is_valid(t) or r.get("truncated", False)
                    for t, r in zip(texts, data, strict=True)
                )
            }
            | {
                "fkgl_mean": fmean(c.fkgl for c in counts),
                "words_mean": fmean(c.words for c in counts),
            }
        )
    return rows


def main() -> None:
    """Write every computed summary file and copy the tables."""
    parser = argparse.ArgumentParser(description="Build the released summary files.")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "summary")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    copy_tables(args.out)
    write_csv(args.out / "split-criterion.csv", split_criterion())
    checkpoints, summary = judge_agreement()
    write_csv(args.out / "judge-agreement.csv", checkpoints)
    write_csv(args.out / "judge-agreement-summary.csv", summary)
    write_csv(args.out / "probe-medians.csv", probe_medians())
    write_csv(args.out / "teacher-fkgl.csv", teacher_fkgl())
    print("wrote", ", ".join(sorted(p.name for p in args.out.iterdir())))


if __name__ == "__main__":
    main()
