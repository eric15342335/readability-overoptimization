"""Ask each model to answer questions at set US grade levels, and measure the FKGL it reaches.

Each question is asked once with no grade instruction and once per grade in ``GRADES``, at
temperature 0. Answers are scored with the training reward's FKGL (``metrics.Readability``) and its
validity check (``rewards.is_valid``, which rejects a leftover ``<think>`` block).

    uv run python scripts/grade_probe.py run --base-url URL --model NAME --label LABEL \
        --questions Q.jsonl --out probe.jsonl [--workers 8] [--max-tokens 1024] [--no-qwen-kwargs]
    uv run python scripts/grade_probe.py summary --inputs probe.jsonl [...] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from readability_overoptimization import llm
from readability_overoptimization import metrics as m
from readability_overoptimization.analysis import mean_ci, write_csv
from readability_overoptimization.cli import _complete_rows
from readability_overoptimization.rewards import is_valid
from readability_overoptimization.rows import _jsonl

GRADED = "{question}\n\nWrite your answer at a US grade {grade} reading level."
GRADES = (6, 8, 10, 12)
CONDITIONS = ("none", *map(str, GRADES))


def prompt(question: str, condition: str) -> str:
    """Return the question alone, or the question with the grade instruction."""
    return question if condition == "none" else GRADED.format(question=question, grade=condition)


def score(answer: str) -> dict[str, Any]:
    """Return validity, FKGL and word count; FKGL is None when the answer is invalid."""
    valid = is_valid(answer)
    counts = m.Readability.of(answer)
    return {"valid": valid, "fkgl": counts.fkgl if valid else None, "words": counts.words}


def run(args: argparse.Namespace) -> None:
    """Ask every missing (question, condition) and append each row as soon as it is scored."""
    done = {(r["label"], r["id"], r["condition"]) for r in _complete_rows(args.out)}
    todo = [
        (q, c)
        for q in _jsonl(args.questions)
        for c in CONDITIONS
        if (args.label, q["id"], c) not in done
    ]
    extra: dict[str, Any] = {"max_tokens": args.max_tokens}
    if not args.no_qwen_kwargs:
        extra |= llm.NO_THINKING  # the same no-thinking switch the policy is sampled with
    cl = llm.client(args.base_url)
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as f:
        tasks = {
            pool.submit(llm.ask, cl, args.model, prompt(q["question"], c), **extra): (q, c)
            for q, c in todo
        }
        for task in as_completed(tasks):
            q, c = tasks[task]
            answer = task.result()
            row = {"label": args.label, "model": args.model, "id": q["id"], "condition": c}
            row |= {"grade": None if c == "none" else int(c), "answer": answer, **score(answer)}
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"Asked {len(todo)}; {len(done)} were already in {args.out}")


def _slope(rows: list[dict[str, Any]]) -> float:
    """Least-squares slope of achieved FKGL on asked grade over valid graded answers."""
    graded = [r for r in rows if r["valid"] and r["grade"] is not None]
    x, y = [r["grade"] for r in graded], [r["fkgl"] for r in graded]
    return float(np.polyfit(x, y, 1)[0]) if len(set(x)) > 1 else float("nan")


def _stats(group: list[dict[str, Any]]) -> dict[str, float]:
    """FKGL with its 95% bootstrap interval, error against the asked grade, words, invalid rate."""
    valid = [r for r in group if r["valid"]]
    mean, low, high = mean_ci([r["fkgl"] for r in valid])
    errors = [abs(r["fkgl"] - r["grade"]) for r in valid if r["grade"] is not None]
    return {
        "fkgl": mean,
        "fkgl_lo": low,
        "fkgl_hi": high,
        "mae": float(np.mean(errors)) if errors else float("nan"),
        "words": float(np.mean([r["words"] for r in group])),
        "invalid": 1 - len(valid) / len(group),
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return one row of statistics per label and condition; the slope is per label."""
    out = []
    for label in dict.fromkeys(r["label"] for r in rows):
        mine = [r for r in rows if r["label"] == label]
        slope = _slope(mine)
        for cond in CONDITIONS:
            if group := [r for r in mine if r["condition"] == cond]:
                head = {"label": label, "condition": cond, "n": len(group), "slope": slope}
                out.append(head | _stats(group))
    return out


def summary(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Print the summary table of every input file and write it as CSV if asked."""
    table = summarize([r for path in args.inputs for r in _jsonl(path)])
    print(
        f"{'label':<20} {'cond':>4} {'n':>4} {'FKGL [95% CI]':>22} {'MAE':>6} {'slope':>6} "
        f"{'words':>7} {'invalid':>7}"
    )
    for t in table:
        ci = f"{t['fkgl']:6.2f} [{t['fkgl_lo']:5.2f}, {t['fkgl_hi']:5.2f}]"
        print(
            f"{t['label']:<20} {t['condition']:>4} {t['n']:>4} {ci:>22} {t['mae']:6.2f} "
            f"{t['slope']:6.2f} {t['words']:7.1f} {t['invalid']:7.1%}"
        )
    if args.csv:
        write_csv(args.csv, table)
    return table


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the run or the summary subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="Ask the questions and append the scored answers.")
    r.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, ending in /v1.")
    r.add_argument("--model", required=True, help="Served model name.")
    r.add_argument("--label", required=True, help="Name stored in every row.")
    r.add_argument("--questions", type=Path, required=True, help="JSONL with id and question.")
    r.add_argument("--out", type=Path, required=True, help="JSONL of answers; resumed.")
    r.add_argument("--workers", type=int, default=8, help="Requests at the same time.")
    r.add_argument("--max-tokens", type=int, default=1024, help="Answer length cap.")
    r.add_argument(
        "--no-qwen-kwargs",
        action="store_true",
        help="Do not send Qwen3's enable_thinking=false (for other models such as DeepSeek).",
    )
    s = sub.add_parser("summary", help="Print per label and condition statistics.")
    s.add_argument("--inputs", type=Path, nargs="+", required=True, help="Answer JSONL files.")
    s.add_argument("--csv", type=Path, help="Also write the table to this CSV file.")
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
    else:
        summary(args)


if __name__ == "__main__":
    main()
