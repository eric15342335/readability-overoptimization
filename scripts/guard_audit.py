"""Audit retrospective guard pass rates and judged quality on guard-ablation trajectories.

In this project, a guard-level k training run only enforced the first k guards from
``GUARD_ORDER`` (numbers, entities, similarity, length). This script evaluates all four guards on
every dev and test rewrite from the guard-level 1-4 runs so we can see how often rewrites would
have tripped Guards 3 and 4 even when those guards were inactive, and how judged quality G (the
log-odds that the judge panel prefers a rewrite over the starting model's rewrite) splits between
rewrites that pass both Guards 3 and 4 versus those that fail either one.

    uv run python scripts/guard_audit.py [--out results/guard_audit.csv]
"""

from __future__ import annotations

import argparse
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import numpy as np
from numpy.typing import NDArray

from readability_overoptimization.analysis import STEP_KIND, log_odds_ci, write_csv
from readability_overoptimization.rewards import (
    GUARD_ORDER,
    GUARDS,
    SIMILARITY_FLOOR,
    _embedder,
)
from readability_overoptimization.rows import _jsonl, _rows_before_torn_tail

AuditRow = dict[str, str | int | float]

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOTS: tuple[tuple[str, Path, re.Pattern[str]], ...] = (
    (
        "dev",
        REPO_ROOT / ".scratch/judge-dev",
        re.compile(r"^dev-unbounded-g([1-4])-kl0-s(\d+)(?:-late)?\.jsonl$"),
    ),
    (
        "test",
        REPO_ROOT / ".scratch/judge-testset",
        re.compile(r"^test-main-unbounded-g([1-4])-kl0-s(\d+)\.jsonl$"),
    ),
)
BATCH_SIZE = 64


@dataclass(frozen=True)
class RunFile:
    """Store one rewrite JSONL file together with the run metadata parsed from its filename."""

    path: Path
    split: str
    guards: int
    seed: int

    @property
    def run(self) -> str:
        """Return the canonical run name shared across dev, late, and test files."""
        return f"unbounded-g{self.guards}-kl0-s{self.seed}"


@dataclass(frozen=True)
class RewriteRow:
    """Store one rewrite paired with its panel verdict from the sibling verdict file."""

    source: str
    rewrite: str
    panel: float | None


def discover_files() -> list[RunFile]:
    """Find all guard-level 1-4 dev and test rewrite files, skipping backups and verdicts."""
    found: list[RunFile] = []
    for split, folder, pattern in ROOTS:
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            match = pattern.fullmatch(path.name)
            if match:
                found.append(RunFile(path, split, int(match[1]), int(match[2])))
    return found


def load_file_groups(path: Path) -> dict[str, list[RewriteRow]]:
    """Read one rewrite file, join its sibling verdicts file, and group rows by checkpoint kind."""
    verdicts = _rows_before_torn_tail(path.with_name(path.stem + ".verdicts.jsonl"))[0]
    panels: dict[tuple[str, int, str], float | None] = {
        (v["kind"], v["n"], v["source"]): v["panel"] for v in verdicts
    }
    groups: dict[str, list[RewriteRow]] = {}
    for raw in _jsonl(path):
        raw_panel = panels.get((raw["kind"], raw["n"], raw["source"]))
        panel = None if raw_panel is None or math.isnan(float(raw_panel)) else float(raw_panel)
        groups.setdefault(raw["kind"], []).append(RewriteRow(raw["source"], raw["rewrite"], panel))
    return groups


def score_pairs(
    pairs: Iterable[tuple[str, str]], batch_size: int = BATCH_SIZE
) -> dict[tuple[str, str], dict[str, float]]:
    """Compute all four guard factors once per unique (source, rewrite) pair.

    Embeddings for the similarity guard are batched across every unique text using the cached CPU
    embedder from ``rewards.py`` so each source and rewrite is encoded only once.
    """
    unique_pairs = list(dict.fromkeys(pairs))
    if not unique_pairs:
        return {}
    texts = list(dict.fromkeys(text for pair in unique_pairs for text in pair))
    raw_emb = _embedder().encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    embeddings: NDArray[np.float32] = np.asarray(raw_emb, dtype=np.float32)
    text_index = {text: i for i, text in enumerate(texts)}
    scored: dict[tuple[str, str], dict[str, float]] = {}
    for source, rewrite in unique_pairs:
        cosine = float(embeddings[text_index[source]] @ embeddings[text_index[rewrite]])
        sim_factor = min(1.0, max(0.0, cosine) / SIMILARITY_FLOOR)
        scored[(source, rewrite)] = {
            name: sim_factor if name == "similarity" else GUARDS[name](source, rewrite)
            for name in GUARD_ORDER
        }
    return scored


def summarize_group(
    run_file: RunFile,
    kind: str,
    rows: Sequence[RewriteRow],
    cache: Mapping[tuple[str, str], Mapping[str, float]],
) -> AuditRow:
    """Build one audit table row for a single run file and checkpoint kind."""
    factors = [cache[(row.source, row.rewrite)] for row in rows]
    judged = [
        (row.panel, factor)
        for row, factor in zip(rows, factors, strict=True)
        if row.panel is not None
    ]
    summary: AuditRow = {
        "run": run_file.run,
        "split": run_file.split,
        "guards": run_file.guards,
        "seed": run_file.seed,
        "kind": kind,
        "n_rewrites": len(rows),
        "n_judged": len(judged),
    }
    for name in GUARD_ORDER:
        summary[f"mean_{name}"] = fmean(factor[name] for factor in factors)
    for name in GUARD_ORDER:
        summary[f"fail_{name}"] = fmean(float(factor[name] < 1.0) for factor in factors)
    return summary | _g34_columns(judged)


def _g34_columns(judged: list[tuple[float, Mapping[str, float]]]) -> AuditRow:
    """Return G over all judged rewrites, and over those that pass or fail guards 3 and 4."""
    all_panels = [panel for panel, _ in judged]
    pass_panels = [
        panel for panel, factor in judged if factor["similarity"] >= 1.0 and factor["length"] >= 1.0
    ]
    fail_panels = [
        panel for panel, factor in judged if factor["similarity"] < 1.0 or factor["length"] < 1.0
    ]
    return {
        "G_all": log_odds_ci(all_panels)[0],
        "G_pass_g34": log_odds_ci(pass_panels)[0],
        "n_pass_g34": len(pass_panels),
        "G_fail_g34": log_odds_ci(fail_panels)[0],
        "n_fail_g34": len(fail_panels),
    }


def _step_key(kind: str) -> tuple[int, str]:
    """Sort step kinds like step10, step30, and step100 numerically before any other kinds."""
    match = STEP_KIND.fullmatch(kind)
    return (int(match[1]), kind) if match else (10**9, kind)


def _fmt_g(value: float) -> str:
    """Format a log-odds score G for the terminal table, using a dash when undefined."""
    return "     -" if math.isnan(value) else f"{value:+6.2f}"


def print_table(rows: Sequence[AuditRow]) -> None:
    """Print a compact summary of guard fail rates and split G scores to standard output."""
    header = (
        f"{'split':<5} {'run':<19} {'kind':<7} {'n':>4} "
        f"{'f_num':>5} {'f_ent':>5} {'f_sim':>5} {'f_len':>5} "
        f"{'G_all':>6} {'G_p34(n)':>11} {'G_f34(n)':>11}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        g_all = _fmt_g(float(row["G_all"]))
        g_pass = f"{_fmt_g(float(row['G_pass_g34']))}({int(row['n_pass_g34']):>3})"
        g_fail = f"{_fmt_g(float(row['G_fail_g34']))}({int(row['n_fail_g34']):>3})"
        print(
            f"{row['split']!s:<5} {row['run']!s:<19} {row['kind']!s:<7} {int(row['n_judged']):>4} "
            f"{float(row['fail_numbers']):>5.2f} {float(row['fail_entities']):>5.2f} "
            f"{float(row['fail_similarity']):>5.2f} {float(row['fail_length']):>5.2f} "
            f"{g_all} {g_pass} {g_fail}"
        )


def main() -> None:
    """Parse command-line options, run the guard audit, write the CSV, and print a table."""
    parser = argparse.ArgumentParser(
        description="Audit all four guards and split judged quality G on guard-ablation runs."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/guard_audit.csv"),
        help="Destination CSV path for the full audit table.",
    )
    args = parser.parse_args()

    entries = [
        (run_file, kind, group)
        for run_file in discover_files()
        for kind, group in load_file_groups(run_file.path).items()
    ]
    entries.sort(key=lambda item: (item[0].split, item[0].guards, item[0].seed, _step_key(item[1])))
    pairs = [(row.source, row.rewrite) for _, _, group in entries for row in group]
    cache = score_pairs(pairs)
    rows = [summarize_group(run_file, kind, group, cache) for run_file, kind, group in entries]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print_table(rows)
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
