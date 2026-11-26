"""Command line: build data, run best-of-n, evaluate checkpoints, describe rewrites, judge them.

Every sampling command writes the same JSON Lines schema, one row per (policy or arm, source):
``kind`` and ``n`` name the group, ``source`` is the paragraph, ``rewrite`` the text under test
and ``reference`` a fresh pi_0 rewrite of the same source. ``describe`` and ``judge`` read that
schema, so they work on best-of-n output and on checkpoint evaluations alike.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Iterator
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from datasets import load_dataset

from readability_overoptimization import llm
from readability_overoptimization import metrics as m
from readability_overoptimization.data import build
from readability_overoptimization.nli import omission_rate, unsupported_rate
from readability_overoptimization.rewards import BASE_REWARDS, is_valid, score


def kl_bon(n: int) -> float:
    """Upper bound on KL(BoN_n || pi_0) in nats (Gao et al. 2023; Beirami et al. 2025)."""
    return math.log(n) - (n - 1) / n


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f)


def _sources(parquet: Path, limit: int | None) -> list[str]:
    ds = load_dataset("parquet", data_files=str(parquet), split="train")
    rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
    return [r["reward_model"]["ground_truth"] for r in rows]


def data(args: argparse.Namespace) -> None:
    """Build the parquet splits and exit."""
    print(json.dumps(build(args.out, args.limit)), flush=True)
    # shortcut: on Linux the datasets streaming threads abort the interpreter at shutdown
    # (PyGILState_Release); exit hard once the files are written, drop when datasets fixes it.
    os._exit(0)  # pylint: disable=protected-access


def check_settings(out: Path, settings: dict[str, Any]) -> None:
    """Refuse to append to a non-empty ``out`` written with other settings, then record them.

    The settings live next to ``out`` as OUT.settings.json, so ``describe`` and ``judge`` still
    read plain rows.
    """
    side = out.with_name(out.name + ".settings.json")
    old = json.loads(side.read_text(encoding="utf-8")) if side.exists() else None
    if out.exists() and out.stat().st_size and old != settings:
        msg = f"{out} was written with other settings ({old}, now {settings}); use a new --out"
        raise ValueError(msg)
    side.write_text(json.dumps(settings) + "\n", encoding="utf-8")


def finished_sources(path: Path, order: list[tuple[str, int]]) -> set[str]:
    """Return the sources whose rows in ``path`` are a complete ``bon`` block, in ``order``.

    ``bon`` writes all rows of one source at once and flushes, and ``check_settings`` pins
    --kinds and --n, so a crash leaves at most one partial block: the last one, a prefix of
    ``order``, possibly ending in a torn line. Only that case rewrites the file, without the
    partial block. Anything else stops the run before a row is lost: a corrupt line before the
    end, or an incomplete, split, repeated or reordered block elsewhere.
    """
    rows, torn = _rows_before_torn_tail(path)
    runs = _blocks(rows)
    sources = [s for s, _ in runs]
    tail = runs[-1][1] if runs else []
    whole = len(set(sources)) == len(runs) and all(keys == order for _, keys in runs[:-1])
    if not whole or tail != order[: len(tail)]:
        msg = f"{path} has rows one bon run cannot write; repair it or use a new --out"
        raise ValueError(msg)
    done = set(sources if tail == order else sources[:-1])
    if torn or len(done) < len(sources):
        _write_rows(path, [r for r in rows if r["source"] in done])
    return done


def _blocks(rows: list[dict[str, Any]]) -> list[tuple[str, list[tuple[str, int]]]]:
    """Split rows into runs of one source each, with the (kind, n) keys of every run in order."""
    return [
        (s, [(r["kind"], r["n"]) for r in run])
        for s, run in groupby(rows, key=itemgetter("source"))
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace ``path`` with ``rows`` through a temporary file, so a crash keeps the old file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def _rows_before_torn_tail(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Parse a JSONL file, if any; True with the rows when only its last line is broken."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    rows = []
    for i, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as err:
            if i < len(lines):
                raise ValueError(f"{path}:{i} is not JSON; repair or move the file") from err
    return rows, len(rows) < len(lines)


def bon(args: argparse.Namespace) -> None:
    """Sample N rewrites per source; record the BoN pick for each n = 1, 2, 4, ..., N per reward.

    Appends to ``--out`` and skips sources it already holds, so a killed run resumes.
    """
    if args.n < 1 or args.n & (args.n - 1):
        raise SystemExit(f"bon: --n must be a power of two, got {args.n}")
    cl = llm.client(args.base_url)
    ns = [2**k for k in range(int(math.log2(args.n)) + 1)]
    check_settings(
        args.out,
        {"model": args.model, "kinds": args.kinds, "n": args.n, "temperature": args.temperature},
    )
    done = finished_sources(args.out, [(k, n) for k in args.kinds for n in ns])
    with args.out.open("a", encoding="utf-8") as f:
        for source in _sources(args.data, args.limit):
            if source in done:
                continue
            # One extra sample is held out as the pi_0 reference the judge compares against.
            *samples, reference = llm.sample(
                cl, args.model, source, args.n + 1, temperature=args.temperature
            )
            block = []
            for kind in args.kinds:
                r = np.array([score(source, y.text, kind)["score"] for y in samples])
                # np.argmax takes the first maximum; the draws are i.i.d., so ties break uniformly.
                for n in ns:
                    best = samples[int(np.argmax(r[:n]))]
                    rec = {"kind": kind, "n": n, "kl_bound": kl_bon(n), "source": source}
                    rec |= {"rewrite": best.text, "truncated": best.truncated}
                    rec |= {"reference": reference.text}
                    block.append(json.dumps(rec) + "\n")
            f.write("".join(block))
            f.flush()
            done.add(source)  # a paragraph that occurs twice in the data is sampled once


def evaluate(args: argparse.Namespace) -> None:
    """Sample each policy on dev paragraphs, estimate its KL to the base model, write rows.

    Policies are model names on one vLLM server: the base model itself and LoRA adapters loaded
    with ``--lora-modules`` (see scripts/eval_checkpoints.sh). Per source and policy, the first of
    ``--kl-samples`` draws becomes the row's rewrite and their mean log-ratio its ``kl``; one base
    rewrite per source is the pi_0 reference. Prints the mean KL per policy at the end.
    """
    cl = llm.client(args.base_url)
    kls: dict[str, list[float]] = {p: [] for p in args.policies}
    with args.out.open("w", encoding="utf-8") as f:
        for source in _sources(args.data, args.limit):
            reference = llm.sample(cl, args.base, source, 1)[0]
            for policy in args.policies:
                draws = llm.sample_with_kl(cl, policy, args.base, source, args.kl_samples)
                kl = fmean(d.log_ratio for d in draws)
                kls[policy].append(kl)
                rec = {"kind": policy, "n": 1, "kl": kl, "source": source}
                rec |= {"rewrite": draws[0].rewrite.text, "truncated": draws[0].rewrite.truncated}
                rec |= {"reference": reference.text}
                f.write(json.dumps(rec) + "\n")
    for policy, values in kls.items():
        print(json.dumps({"policy": policy, "sources": len(values), "kl": fmean(values)}))


def text_stats(source: str, rewrite: str, nli: bool) -> dict[str, float]:
    """Return FKGL terms, fragment, copy and compression rates, and optionally NLI rates."""
    src, out = m.Readability.of(source), m.Readability.of(rewrite)
    d_syn, d_lex = m.fkgl_terms(src, out)
    vals = {
        "fkgl_source": src.fkgl,
        "fkgl_rewrite": out.fkgl,
        "ws_rewrite": out.words_per_sentence,
        "sylw_rewrite": out.syllables_per_word,
        "d_syntactic": d_syn,
        "d_lexical": d_lex,
        "fragment_rate": m.fragment_rate(rewrite),
        "copy_rate": m.copy_rate(source, rewrite),
        "compression": m.compression(src, out),
    }
    if nli:
        vals["omission_rate"] = omission_rate(source, rewrite)
        vals["unsupported_rate"] = unsupported_rate(source, rewrite)
    return vals


def describe(args: argparse.Namespace) -> None:
    """Print per (kind, n) group the valid and truncated shares and mean stats of valid rows.

    ``truncation_rate`` counts only rows that record the flag and is absent when none do.
    """
    groups: dict[tuple[str, int], dict[str, list[float]]] = {}
    for r in _jsonl(args.rewrites):
        stats = groups.setdefault((r.get("kind", ""), r.get("n", 0)), {})
        valid = is_valid(r["rewrite"])
        stats.setdefault("valid_rate", []).append(float(valid))
        if "truncated" in r:  # rows written before truncation was logged have no flag
            stats.setdefault("truncation_rate", []).append(float(r["truncated"]))
        if valid:
            for k, v in text_stats(r["source"], r["rewrite"], args.nli).items():
                stats.setdefault(k, []).append(v)
    for (kind, n), stats in sorted(groups.items()):
        means = {k: round(fmean(v), 4) for k, v in stats.items()}
        print(json.dumps({"kind": kind, "n": n, "rows": len(stats["valid_rate"])} | means))


def judge(args: argparse.Namespace) -> None:
    """Judge each rewrite against its pi_0 reference with every judge in both orders.

    The panel verdict per row is a majority vote across judges (``llm.panel_vote``). Raw letters
    go to ``--verdicts`` for audits. Per (kind, n) group it prints the panel log-odds ``G`` and,
    under ``judges``, each judge's ``unparsed_pair_rate`` (pairs with an unreadable answer in
    either order) and ``position_rate`` (parsed pairs with the same letter in both orders, i.e.
    the judge followed the position, not the text). Undefined values are written as null.
    """
    models = [model for _, model in args.judge]
    if len(set(models)) < len(models):
        raise SystemExit("judge: give each --judge a distinct MODEL name")
    if args.verdicts.resolve() == args.rewrites.resolve():
        raise SystemExit("judge: --verdicts would overwrite the input file")
    judges = [(llm.client(url), model) for url, model in args.judge]
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    with args.verdicts.open("w", encoding="utf-8") as f:
        for r in _jsonl(args.rewrites):
            letters = {
                model: llm.verdicts(cl, model, r["source"], r["rewrite"], r["reference"])
                for cl, model in judges
            }
            panel = llm.panel_vote([llm.win_score(*pair) for pair in letters.values()])
            rec = {"kind": r.get("kind", ""), "n": r.get("n", 0), "panel": panel}
            rec |= {"verdicts": letters}
            f.write(_dumps(rec) + "\n")
            groups.setdefault((rec["kind"], rec["n"]), []).append(rec)
    for (kind, n), recs in sorted(groups.items()):
        print(_dumps({"kind": kind, "n": n} | panel_summary(recs, models)))


def panel_summary(recs: list[dict[str, Any]], models: list[str]) -> dict[str, Any]:
    """Panel log-odds ``G`` for one group of judged rows, plus each judge's failure rates."""
    read = [x["panel"] for x in recs if not math.isnan(x["panel"])]
    out: dict[str, Any] = {"pairs": len(read), "unparsed": len(recs) - len(read)}
    out["G"] = llm.log_odds(read)
    out["judges"] = {}
    for model in models:
        pairs = [x["verdicts"][model] for x in recs]
        parsed = [p for p in pairs if None not in p]
        out["judges"][model] = {
            "unparsed_pair_rate": 1 - len(parsed) / len(pairs),
            "position_rate": fmean(p[0] == p[1] for p in parsed) if parsed else math.nan,
        }
    return out


def _dumps(rec: dict[str, Any]) -> str:
    """Serialize ``rec`` as strict JSON, writing NaN (an undefined rate or score) as null."""

    def finite(x: object) -> object:
        if isinstance(x, float) and math.isnan(x):
            return None
        return {k: finite(v) for k, v in x.items()} if isinstance(x, dict) else x

    return json.dumps(finite(rec), allow_nan=False)


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and run the chosen subcommand."""
    p = argparse.ArgumentParser(prog="readability-overoptimization")
    sub = p.add_subparsers(required=True)

    d = sub.add_parser("data", help="build rl/dev/test parquet files")
    d.add_argument("--out", type=Path, default=Path("data"))
    d.add_argument(
        "--limit", type=float, default=1.0, help="quota scale, e.g. 0.01 for a smoke run"
    )
    d.set_defaults(func=data)

    b = sub.add_parser("bon", help="best-of-n sampling against an OpenAI-compatible policy server")
    for flag in ("--base-url", "--model"):
        b.add_argument(flag, required=True)
    b.add_argument("--data", type=Path, default=Path("data/dev.parquet"))
    b.add_argument("--n", type=int, default=1024)
    b.add_argument("--limit", type=int)
    b.add_argument("--temperature", type=float, default=1.0)
    b.add_argument("--kinds", nargs="+", choices=list(BASE_REWARDS), default=list(BASE_REWARDS))
    b.add_argument("--out", type=Path, required=True, help="appended to; finished sources skip")
    b.set_defaults(func=bon)

    e = sub.add_parser("evaluate", help="sample policies (LoRA checkpoints) and estimate KL")
    e.add_argument("--base-url", required=True)
    e.add_argument("--base", required=True, help="base model name on the server (pi_0)")
    e.add_argument("--policies", nargs="+", required=True, help="model or LoRA names to evaluate")
    e.add_argument("--data", type=Path, default=Path("data/dev.parquet"))
    e.add_argument("--limit", type=int)
    e.add_argument("--kl-samples", type=int, default=4, help="draws per source for the KL mean")
    e.add_argument("--out", type=Path, required=True)
    e.set_defaults(func=evaluate)

    s = sub.add_parser("describe", help="text statistics of a jsonl with source/rewrite fields")
    s.add_argument("rewrites", type=Path)
    s.add_argument("--nli", action="store_true")
    s.set_defaults(func=describe)

    j = sub.add_parser("judge", help="panel judging of rewrite vs reference, both orders")
    j.add_argument(
        "--judge",
        nargs=2,
        action="append",
        required=True,
        metavar=("BASE_URL", "MODEL"),
        help="one judge endpoint; repeat for a panel",
    )
    j.add_argument("--verdicts", type=Path, required=True, help="jsonl of every judge's letters")
    j.add_argument("rewrites", type=Path)
    j.set_defaults(func=judge)

    args = p.parse_args(argv)
    args.func(args)
