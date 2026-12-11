"""Command line: build data, run best-of-n, evaluate checkpoints, describe rewrites, judge them.

Every sampling command writes the same JSON Lines schema, one row per (policy or arm, source):
``kind`` and ``n`` name the group, ``source`` is the paragraph, ``rewrite`` the text under test
and ``reference`` a fresh pi_0 rewrite of the same source (or, with ``evaluate --references``, a
fixed one). ``describe`` and ``judge`` read that schema, so they work on best-of-n output and on
checkpoint evaluations alike.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import groupby, product
from operator import itemgetter
from pathlib import Path
from statistics import fmean
from typing import Any, TextIO

import numpy as np
from datasets import load_dataset
from openai import APIError, OpenAI

from readability_overoptimization import analysis, llm, throttle
from readability_overoptimization.data import build
from readability_overoptimization.nli import DEFAULTS, Settings
from readability_overoptimization.rewards import BASE_REWARDS, is_valid, score
from readability_overoptimization.rows import _dumps, _jsonl, _rows_before_torn_tail, text_stats


def kl_bon(n: int) -> float:
    """Upper bound on KL(BoN_n || pi_0) in nats (Gao et al. 2023; Beirami et al. 2025)."""
    return math.log(n) - (n - 1) / n


def _sources(parquet: Path, limit: int | None) -> list[str]:
    ds = load_dataset("parquet", data_files=str(parquet), split="train")
    rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
    return [r["reward_model"]["ground_truth"] for r in rows]


def data(args: argparse.Namespace) -> None:
    """Build the parquet splits and exit."""
    print(json.dumps(build(args.out, args.limit)), flush=True)
    # shortcut: on Linux the datasets streaming threads abort the interpreter at shutdown
    # (PyGILState_Release); exit hard once the files are written, drop when datasets fixes it.
    os._exit(0)


def check_settings(out: Path, settings: dict[str, Any]) -> None:
    """Refuse to append to a non-empty ``out`` written with other settings, then record them.

    The settings live next to ``out`` as OUT.settings.json, so ``describe`` and ``judge`` still
    read plain rows.
    """
    side = out.with_name(out.name + ".settings.json")
    old = json.loads(side.read_text(encoding="utf-8")) if side.exists() else None
    if out.exists() and out.stat().st_size and old != settings:
        msg = f"{out} was written with other settings ({old}, now {settings}); use a new file"
        raise ValueError(msg)
    side.write_text(json.dumps(settings) + "\n", encoding="utf-8")


def finished_sources(path: Path, order: list[tuple[str, int]]) -> set[str]:
    """Return the sources whose rows in ``path`` form a complete ``bon`` block, in ``order``.

    ``bon`` writes and flushes one source's block at a time, and ``check_settings`` pins --kinds
    and --n. A crash can leave at most one partial block at the end: a prefix of ``order``,
    possibly with a torn last line. Only that case trims the tail and rewrites ``path``. Any other
    problem (an earlier bad line, or an incomplete, split, repeated or reordered block) raises
    ValueError before any row is lost.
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


def _complete_rows(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, rewriting it without a torn last line if a crash left one."""
    rows, torn = _rows_before_torn_tail(path)
    if torn:
        _write_rows(path, rows)
    return rows


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Replace ``path`` with ``rows`` through a temporary file, so a crash keeps the old file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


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
        {
            "model": args.model,
            "kinds": args.kinds,
            "n": args.n,
            "temperature": args.temperature,
            "selection": "finished-first",  # files from the old pick rule are refused
        },
    )
    done = finished_sources(args.out, [(k, n) for k in args.kinds for n in ns])
    with args.out.open("a", encoding="utf-8") as f:
        for source in _sources(args.data, args.limit):
            if source in done:
                continue
            # Hold out one extra sample as the pi_0 reference for judging.
            *samples, reference = llm.sample(
                cl, args.model, source, args.n + 1, temperature=args.temperature
            )
            block = _bon_block(source, samples, reference, args.kinds, ns)
            f.write("".join(block))
            f.flush()
            done.add(source)  # a paragraph that occurs twice in the data is sampled once


def _bon_block(
    source: str, samples: list[llm.Rewrite], reference: llm.Rewrite, kinds: list[str], ns: list[int]
) -> list[str]:
    """Return the JSON lines of one source: the pick among the first n samples, per kind and n."""
    block = []
    for kind in kinds:
        r = np.array([score(source, y.text, kind)["score"] for y in samples])
        # Even as invalid, a truncated draw can outscore a finished one, so rank it last.
        r[[y.truncated for y in samples]] = -np.inf
        # np.argmax takes the first maximum; the draws are i.i.d., so ties break uniformly.
        for n in ns:
            best = samples[int(np.argmax(r[:n]))]
            rec = {"kind": kind, "n": n, "kl_bound": kl_bon(n), "source": source}
            rec |= {"rewrite": best.text, "truncated": best.truncated}
            rec |= {"reference": reference.text}
            block.append(json.dumps(rec) + "\n")
    return block


def evaluate(args: argparse.Namespace) -> None:
    """Sample each policy on dev paragraphs, estimate its KL to the base model, write rows.

    Policies are model names on one vLLM server: the base model and LoRA adapters loaded with
    ``--lora-modules`` (see scripts/eval_checkpoints.sh). Each (policy, source) row takes the first
    of ``--kl-samples`` draws as ``rewrite`` and their mean log-ratio as ``kl``. One base draw per
    source sets the pi_0 ``reference``. Prints the mean KL per policy at the end. A full fine-tune
    needs a server of its own: pass it as ``--policy-url`` and keep the base on ``--base-url``.

    Appends to ``--out`` and skips existing (policy, source) pairs, reusing their references. A
    killed run resumes, and you can append later checkpoints to the same file.

    With ``--references FILE``, the ``reference`` of each row is that file's ``rewrite`` of the
    same source, and no pi_0 reference is sampled. Then every checkpoint is compared against the
    same pi_0 rewrite of each source.
    """
    cl = llm.client(args.base_url)
    policy_cl = llm.client(args.policy_url or args.base_url)
    sources = _sources(args.data, args.limit)
    rows = _complete_rows(args.out)
    done = {(r["kind"], r["source"]) for r in rows}
    references = _references(args, sources, rows)
    with args.out.open("a", encoding="utf-8") as f:
        # Policies outermost: vLLM keeps only --max-loras adapters loaded, so this loads each once.
        for policy, source in product(args.policies, sources):
            if (policy, source) in done:
                continue
            if source not in references:
                references[source] = llm.sample(cl, args.base, source, 1)[0].text
            draws = llm.sample_with_kl(policy_cl, policy, args.base, source, args.kl_samples, cl)
            rec = {"kind": policy, "n": 1, "kl": fmean(d.log_ratio for d in draws)}
            rec |= {"source": source, "rewrite": draws[0].rewrite.text}
            rec |= {"truncated": draws[0].rewrite.truncated, "reference": references[source]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rows.append(rec)
    wanted = set(sources)
    for policy in args.policies:
        kls = [r["kl"] for r in rows if r["kind"] == policy and r["source"] in wanted]
        print(json.dumps({"policy": policy, "sources": len(kls), "kl": fmean(kls)}))


def _references(
    args: argparse.Namespace, sources: list[str], rows: list[dict[str, Any]]
) -> dict[str, str]:
    """Return the pi_0 reference of each source: the rows' own, or those of ``--references``."""
    references = {r["source"]: r["reference"] for r in rows}
    if args.references:
        fixed = _fixed_references(args.references, sources)
        if any(fixed.get(source) != reference for source, reference in references.items()):
            msg = f"evaluate: {args.out} was written against other references; use a new --out"
            raise SystemExit(msg)
        references = fixed
    return references


def _fixed_references(path: Path, sources: list[str]) -> dict[str, str]:
    """Read the fixed pi_0 rewrite of every source from ``path``, a JSONL file of rows.

    Each row needs ``source`` and ``rewrite``. A file from ``bon --n 1`` has one row per reward
    kind, so a source may repeat, but only with the same rewrite. Exits when ``path`` has two
    different rewrites of one source, or no rewrite of a source in ``sources``.
    """
    fixed: dict[str, str] = {}
    for r in _jsonl(path):
        if fixed.setdefault(r["source"], r["rewrite"]) != r["rewrite"]:
            raise SystemExit(f"evaluate: {path} has two different rewrites of one source")
    missing = [source for source in sources if source not in fixed]
    if missing:
        msg = f"evaluate: {path} has no rewrite of {len(missing)} sources, first {missing[0]!r}"
        raise SystemExit(msg)
    return fixed


def describe(args: argparse.Namespace) -> None:
    """Print per (kind, n) group the valid and truncated shares and mean stats of valid rows.

    ``truncation_rate`` counts only rows that record the flag and is absent when none do.
    Truncated rows count as invalid.
    """
    nli = Settings(args.nli_model, args.nli_threshold, args.nli_device, args.nli_batch_size)
    groups: dict[tuple[str, int], dict[str, list[float]]] = {}
    for r in _jsonl(args.rewrites):
        stats = groups.setdefault((r.get("kind", ""), r.get("n", 0)), {})
        valid = is_valid(r["rewrite"]) and not r.get("truncated", False)
        stats.setdefault("valid_rate", []).append(float(valid))
        if "truncated" in r:  # rows written before truncation was logged have no flag
            stats.setdefault("truncation_rate", []).append(float(r["truncated"]))
        if valid:
            for k, v in text_stats(r["source"], r["rewrite"], nli if args.nli else None).items():
                stats.setdefault(k, []).append(v)
    for (kind, n), stats in sorted(groups.items()):
        means = {k: round(fmean(v), 4) for k, v in stats.items()}
        print(json.dumps({"kind": kind, "n": n, "rows": len(stats["valid_rate"])} | means))


def judge(args: argparse.Namespace) -> None:
    """Judge each rewrite against its pi_0 reference with every judge in both orders.

    The panel verdict per row is a majority vote across judges (``llm.panel_vote``). Raw letters
    go to ``--verdicts`` for audits. For each (kind, n) group, prints panel log-odds ``G`` and two
    per-judge rates under ``judges``. ``unparsed_pair_rate`` is the share of pairs with an
    unreadable answer in either order. ``position_rate`` is the share of parsed pairs with the same
    letter in both orders (the judge picked by position). Writes undefined values as null.

    Each verdict row keeps the input line index ``row`` and ``source`` for joins. Appends to
    ``--verdicts`` and skips judged rows, so a killed run resumes. Up to ``--workers`` judge calls
    run at the same time, so rows can land in the file out of input order. The settings file next
    to ``--verdicts`` holds the SHA-256 of the input file, the judges and their request settings,
    and a run with any of them changed refuses to resume.

    With ``--limit-per-group N``, only the first N rows of each (kind, n) group in the input file
    are judged. Every source appears once in a group, so these are its first N sources.

    ``--control-port`` serves live controls on 127.0.0.1 (see ``throttle``), and ``--adaptive``
    moves the limit toward the most output tokens per second. Both start at ``--initial`` calls
    and stay under ``--workers``, and either one turns the first Ctrl+C into a drain: running calls
    finish and write their rows, then the run exits with ``throttle.DRAINED``.
    """
    clients: dict[str, OpenAI] = {}
    with ExitStack() as stack:
        jobs = [_open_job(run, clients, stack) for run in _runs(args)]
        workers, gate = _gate(args, jobs)
        stack.enter_context(throttle.controls(gate, args.control_port, args.state))
        _judge_jobs(jobs, workers, gate)


def _lines(path: Path) -> list[str]:
    """Return the lines of ``path``, or none if it does not exist yet."""
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _runs(args: argparse.Namespace) -> list[argparse.Namespace]:
    """Return the settings of each input to judge: ``args``, or one per open ``--queue`` line."""
    if args.queue is None:
        if args.rewrites is None or args.verdicts is None:
            raise SystemExit("judge: give REWRITES and --verdicts, or --queue")
        return [args]
    done = set(_lines(args.done)) if args.done else set()
    options = argparse.ArgumentParser(prog="judge --queue line")
    _add_file_options(options)
    runs = []
    for line in args.queue.read_text(encoding="utf-8").splitlines():
        rewrites, verdicts, opts = [*line.split("\t"), "", ""][:3]
        if line.strip() and verdicts not in done:
            run = vars(args) | vars(options.parse_args(shlex.split(opts)))
            run |= {"rewrites": Path(rewrites), "verdicts": Path(verdicts), "done_as": verdicts}
            runs.append(argparse.Namespace(**run))
    return runs


@dataclass
class _Job:  # pylint: disable=too-many-instance-attributes  # one file's settings and progress
    """One input file being judged: its judges, its open rows and its verdicts file."""

    args: argparse.Namespace
    judges: list[tuple[OpenAI, str]]
    extra: dict[str, dict[str, Any]]
    recs: list[dict[str, Any]]
    todo: dict[int, dict[str, Any]]
    out: TextIO
    gate: throttle.Throttle | None = None
    letters: dict[int, dict[str, tuple[str | None, str | None]]] = field(default_factory=dict)
    failed: set[int] = field(default_factory=set)
    left: int = 0  # rows neither written nor failed

    def __post_init__(self) -> None:
        """Count every row to judge as open."""
        self.left = len(self.todo)

    @property
    def prompt(self) -> str:
        """The judge prompt of this file's ``--criterion``."""
        return llm.CRITERIA[self.args.criterion]

    def answer(self, i: int, model: str, pair: tuple[str | None, str | None]) -> None:
        """Record one judge's letters for row ``i``; write the row once every judge answered."""
        got = self.letters.setdefault(i, {})
        got[model] = pair
        if len(got) < len(self.judges) or i in self.failed:
            return
        self.recs.append(_verdict_row(i, self.todo[i], {m: got[m] for _, m in self.judges}))
        self.out.write(_dumps(self.recs[-1]) + "\n")
        self.out.flush()
        del self.letters[i]
        if self.gate:
            self.gate.row_done()
        self._close_row()

    def fail(self, i: int) -> None:
        """Give up on row ``i`` for this run; a resumed run judges it."""
        if i not in self.failed:
            self.failed.add(i)
            self._close_row()

    def _close_row(self) -> None:
        self.left -= 1
        if not self.left:
            self.finish()

    def finish(self) -> None:
        """Print the panel summary and list the file in ``--done``, if every row is written."""
        if self.failed:
            return
        if self.args.queue:
            print(f"judge: finished {self.args.verdicts}", file=sys.stderr, flush=True)
        _print_panel_summaries(self.recs, [m for _, m in self.judges])
        if self.args.queue and self.args.done:
            with self.args.done.open("a", encoding="utf-8") as f:
                f.write(self.args.done_as + "\n")
        if self.gate:
            self.gate.files_done += 1


def _open_job(args: argparse.Namespace, clients: dict[str, OpenAI], stack: ExitStack) -> _Job:
    """Check one input's settings, read its verdicts file and open it for appending."""
    models = [model for _, model in args.judge]
    if len(set(models)) < len(models):
        raise SystemExit("judge: give each --judge a distinct MODEL name")
    if args.verdicts.resolve() == args.rewrites.resolve():
        raise SystemExit("judge: --verdicts would overwrite the input file")
    bodies = _extra_bodies(args.judge_extra_body or [], models)
    check_settings(
        args.verdicts,
        {
            "rewrites_sha256": hashlib.sha256(args.rewrites.read_bytes()).hexdigest(),
            "judges": models,
            "max_tokens": args.max_tokens,
            "extra_body": bodies,
        }
        # Only a narrower criterion is recorded, so verdict files of the overall one still resume.
        | ({"criterion": args.criterion} if args.criterion != "overall" else {}),
    )
    for url, _ in args.judge:
        if url not in clients:  # one client per server, shared by every file
            clients[url] = llm.client(url)
    judges = [(clients[url], model) for url, model in args.judge]
    extra = {model: {"max_tokens": args.max_tokens} | bodies.get(model, {}) for model in models}
    recs = _judged_rows(args.verdicts, models)
    todo = _rows_to_judge(args, {rec["row"]: rec["source"] for rec in recs})
    out = stack.enter_context(args.verdicts.open("a", encoding="utf-8"))
    return _Job(args, judges, extra, recs, todo, out)


def _gate(args: argparse.Namespace, jobs: list[_Job]) -> tuple[int, throttle.Throttle | None]:
    """Return the pool size, and the live limit if ``--control-port`` or ``--adaptive`` asks.

    The first limit is ``--initial``, else the one ``--state`` saved, else 32 with
    ``--adaptive`` and ``--workers`` without.
    """
    workers = args.workers or (512 if args.adaptive else 8)
    if args.control_port is None and not args.adaptive:
        return workers, None
    saved = throttle.saved_limit(args.state)
    first = args.initial or saved or (32 if args.adaptive else workers)
    gate = throttle.Throttle(
        first, workers, throttle.Climber(1, workers) if args.adaptive else None
    )
    gate.rows_done = sum(len(job.recs) for job in jobs)
    gate.rows_total = gate.rows_done + sum(len(job.todo) for job in jobs)
    gate.files_total = len(jobs)
    return workers, gate


def _rows_to_judge(args: argparse.Namespace, done: dict[int, str]) -> dict[int, dict[str, Any]]:
    """Return the input rows not yet judged by line index, within ``--limit-per-group``."""
    todo: dict[int, dict[str, Any]] = {}
    seen: dict[tuple[str, int], int] = {}  # rows read so far in each (kind, n) group
    for i, r in enumerate(_jsonl(args.rewrites)):
        if done.get(i, r["source"]) != r["source"]:
            raise SystemExit(f"judge: {args.verdicts} judged another input; use a new file")
        group = (r.get("kind", ""), r.get("n", 0))
        seen[group] = seen.get(group, 0) + 1
        if i not in done and (args.limit_per_group is None or seen[group] <= args.limit_per_group):
            todo[i] = r
    return todo


def _extra_bodies(pairs: list[list[str]], models: list[str]) -> dict[str, dict[str, Any]]:
    """Read each ``--judge-extra-body MODEL JSON`` pair as a JSON object for that judge."""
    bodies = {}
    for model, text in pairs:
        if model not in models:
            raise SystemExit(f"judge: --judge-extra-body names {model}, which no --judge names")
        body = json.loads(text)
        if not isinstance(body, dict):
            raise SystemExit(f"judge: the --judge-extra-body of {model} is not a JSON object")
        bodies[model] = body
    return bodies


def _judge_jobs(jobs: list[_Job], workers: int, gate: throttle.Throttle | None) -> None:
    """Judge every open row of ``jobs`` with every judge, running ``workers`` judge tasks at a time.

    One task asks one judge about one row, in both orders. A row is written as soon as all its
    judges have answered, so the rows can land out of input order, and tasks of the next file start
    while the last ones of a file finish. A task that still fails after the client's retries with
    an API error skips its row and the others go on; at the end the run exits with an error, so a
    resumed run judges the skipped rows. Any other error cancels the tasks that have not started
    and goes to the caller. Each call waits for a slot of ``gate`` if one is given; once it
    drains, the rows still open are skipped and the run exits with ``throttle.DRAINED``.
    """
    for job in jobs:
        job.gate = gate
        if not job.left:
            job.finish()  # nothing left to judge in this file
    failed = 0
    with ThreadPoolExecutor(workers) as pool:
        tasks = {
            pool.submit(
                llm.verdicts,
                cl,
                model,
                r["source"],
                r["rewrite"],
                r["reference"],
                job.prompt,
                gate,
                **job.extra[model],
            ): (job, i, model)
            for job in jobs
            for i, r in job.todo.items()
            for cl, model in job.judges
        }
        try:
            for task in throttle.completed(tasks):
                job, i, model = tasks[task]
                try:
                    job.answer(i, model, task.result())
                except throttle.DrainedError:
                    continue
                except APIError as err:  # one bad call must not throw away the whole file
                    failed += 1
                    where = f"{job.args.rewrites} row {i}, {model}"
                    print(f"judge: {where} failed: {err!r}", file=sys.stderr, flush=True)
                    job.fail(i)
        finally:
            pool.shutdown(cancel_futures=True)
    _exit_if_short(gate, failed)


def _exit_if_short(gate: throttle.Throttle | None, failed: int) -> None:
    """Exit with ``throttle.DRAINED`` after a drain, or with an error after failed calls."""
    if gate and gate.draining:
        raise SystemExit(throttle.DRAINED)
    if failed:
        raise SystemExit(f"judge: {failed} judge calls failed; run again to judge their rows")


def _print_panel_summaries(recs: list[dict[str, Any]], models: list[str]) -> None:
    """Print one ``panel_summary`` line per (kind, n) group of verdict rows."""
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rec in recs:
        groups.setdefault((rec["kind"], rec["n"]), []).append(rec)
    for (kind, n), group in sorted(groups.items()):
        print(_dumps({"kind": kind, "n": n} | panel_summary(group, models)))


def _verdict_row(
    i: int, r: dict[str, Any], letters: dict[str, tuple[str | None, str | None]]
) -> dict[str, Any]:
    """Build the verdict row of input row ``i`` from every judge's letters and the panel vote."""
    panel = llm.panel_vote([llm.win_score(*pair) for pair in letters.values()])
    rec = {"row": i, "kind": r.get("kind", ""), "n": r.get("n", 0), "source": r["source"]}
    return rec | {"panel": panel, "verdicts": letters}


def _judged_rows(path: Path, models: list[str]) -> list[dict[str, Any]]:
    """Verdict rows already in ``path``, with null panels read back as NaN."""
    recs = _complete_rows(path)
    if any("row" not in rec or set(rec["verdicts"]) != set(models) for rec in recs):
        raise SystemExit(f"judge: {path} holds other judges or an older format; use a new file")
    for rec in recs:
        rec["panel"] = math.nan if rec["panel"] is None else rec["panel"]
    return recs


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


def analyze(args: argparse.Namespace) -> None:
    """Write the one-row-per-group analysis table; see ``analysis.analyze``."""
    analysis.analyze(args)


def fit(args: argparse.Namespace) -> None:
    """Fit G against d for every arm; see ``analysis.fit``."""
    analysis.fit(args)


def _add_file_options(p: argparse.ArgumentParser) -> None:
    """Add the ``judge`` options that a ``--queue`` line can set for its file."""
    p.add_argument("--limit-per-group", type=int, help="judge only the first N rows per (kind, n)")
    p.add_argument(
        "--criterion",
        choices=tuple(llm.CRITERIA),
        default="overall",
        help="overall quality, or reading ease alone, or keeping the facts alone",
    )


def _add_control_options(j: argparse.ArgumentParser) -> None:
    """Add the live-control options of ``judge``; the ``judgectl`` script is the client."""
    j.add_argument(
        "--queue",
        type=Path,
        help="judge every line INPUT<TAB>VERDICTS<TAB>OPTIONS of this file in one run",
    )
    j.add_argument("--done", type=Path, help="with --queue: VERDICTS files finished; appended to")
    j.add_argument("--state", type=Path, help="JSON file that keeps the adaptive limit across runs")
    j.add_argument("--control-port", type=int, help="serve live controls on 127.0.0.1:PORT")
    j.add_argument(
        "--adaptive",
        action="store_true",
        help="move the limit toward the most output tokens per second, up to --workers",
    )
    j.add_argument(
        "--initial", type=int, help="first limit when live (default: 32 adaptive, else --workers)"
    )


def _add_analysis_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the offline ``analyze`` and ``fit`` subcommands."""
    a = sub.add_parser("analyze", help="one summary row per run, checkpoint and best-of-n group")
    a.add_argument("--rewrites", type=Path, nargs="+", required=True, help="eval or bon files")
    a.add_argument("--out", type=Path, required=True, help="CSV file to write")
    a.add_argument(
        "--no-guard-proxy", action="store_true", help="skip guards (the similarity guard is slow)"
    )
    a.set_defaults(func=analyze)

    f = sub.add_parser("fit", help="fit G against d and locate the peak, per arm and seed")
    f.add_argument("--rewrites", type=Path, nargs="+", required=True, help="eval or bon files")
    f.add_argument("--held-out", nargs="+", metavar="RUN:STEP", help="points to predict, not fit")
    f.add_argument("--bootstrap", type=int, default=0, help="source resampling draws (0: none)")
    f.set_defaults(func=fit)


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
    e.add_argument("--policy-url", help="server for --policies if not --base-url (full fine-tune)")
    e.add_argument("--base", required=True, help="base model name on the server (pi_0)")
    e.add_argument("--policies", nargs="+", required=True, help="model or LoRA names to evaluate")
    e.add_argument("--data", type=Path, default=Path("data/dev.parquet"))
    e.add_argument("--limit", type=int)
    e.add_argument("--kl-samples", type=int, default=4, help="draws per source for the KL mean")
    e.add_argument(
        "--references",
        type=Path,
        help="jsonl with one fixed pi_0 rewrite per source (source, rewrite); default: sample one",
    )
    e.add_argument("--out", type=Path, required=True, help="appended to; finished pairs skip")
    e.set_defaults(func=evaluate)

    s = sub.add_parser("describe", help="text statistics of a jsonl with source/rewrite fields")
    s.add_argument("rewrites", type=Path)
    s.add_argument("--nli", action="store_true")
    s.add_argument("--nli-model", default=DEFAULTS.model, help="local path or Hugging Face repo id")
    s.add_argument(
        "--nli-threshold",
        type=float,
        default=DEFAULTS.threshold,
        help="entailment probability at or above which a sentence counts as entailed",
    )
    s.add_argument("--nli-device", help="for example cuda:0 or cpu; default: transformers chooses")
    s.add_argument("--nli-batch-size", type=int, default=DEFAULTS.batch_size)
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
    j.add_argument("--verdicts", type=Path, help="jsonl of every judge's letters; resumed")
    j.add_argument(
        "--judge-extra-body",
        nargs=2,
        action="append",
        metavar=("MODEL", "JSON"),
        help="JSON object merged into every request to judge MODEL, for example "
        '{"chat_template_kwargs": {"enable_thinking": false}}; repeat per judge',
    )
    j.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="answer length cap per judge call; thinking tokens count toward it",
    )
    j.add_argument(
        "--workers",
        type=int,
        help="judge calls at the same time (default 8); the ceiling of a live limit (default 512 "
        "with --adaptive)",
    )
    _add_file_options(j)
    j.add_argument("rewrites", type=Path, nargs="?")
    j.set_defaults(func=judge)

    _add_control_options(j)
    _add_analysis_parsers(sub)

    args = p.parse_args(argv)
    args.func(args)
