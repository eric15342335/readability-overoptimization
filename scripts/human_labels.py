"""Export blind pairs for human labelling in Label Studio, and score the labels against GLM.

The human labels check the GLM judge. Each labelled pair is the same comparison that GLM made: a
trained rewrite against the starting model's rewrite of the same test paragraph. The plan is in
``.planning/2026-11-22-fkgl-overoptimization/human_labels_plan.md`` and the labelling rules are in
``human_labels_guideline.md`` in the same folder.

The ``export`` subcommand samples 150 pairs from the judged test files, stratified by training
stage and by the GLM verdict class. It puts the trained rewrite on side A or side B at random and
writes four files: ``tasks.json`` (the items to import into Label Studio), ``retest.json`` (30
repeated items with the sides swapped), ``config.xml`` (the Label Studio page layout) and
``key.jsonl`` (the answer key).

The author must not open ``key.jsonl`` until all labels are saved and exported, because the key
says which side holds the trained rewrite and which GLM verdict class each pair came from. The key
must also never be regenerated after labelling starts, so ``export`` refuses to overwrite it
unless ``--force`` is given.

The ``score`` subcommand reads a Label Studio JSON export, undoes the side shuffle with the key,
and compares the human answers with the GLM verdict classes. It prints the agreement figures and
writes them to a CSV file. It refuses a partial export. It also compares the first 113 labels made
with the rest: the time per label, the answers and the fact marks on trained rewrites.

The ``prelim`` subcommand checks a partial export without the key or any judge verdict: the time
per item, the A/B side balance, the tie rate and the fact boxes against the entity guard.

    uv run python scripts/human_labels.py export [--seed 20261207] [--out .scratch/human-labels]
    uv run python scripts/human_labels.py score EXPORT.json [--retest RETEST_EXPORT.json]
    uv run python scripts/human_labels.py prelim EXPORT.json [--tasks TASKS.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binomtest, fisher_exact

from readability_overoptimization import llm
from readability_overoptimization import metrics as m
from readability_overoptimization.analysis import write_csv
from readability_overoptimization.kappa import (
    CLASSES,
    Statistic,
    agreement,
    bootstrap_ci,
    cohen_kappa,
)
from readability_overoptimization.rows import _jsonl, _rows_before_torn_tail

REPO_ROOT = Path(__file__).resolve().parent.parent
POOL_DIR = REPO_ROOT / ".scratch/judge-testset"
OUT_DIR = REPO_ROOT / ".scratch/human-labels"
SEED = 20261207
# The score prints a hint when the two judges' kappa beats both human-judge kappas by this much.
HINT_MARGIN = 0.2
# The prelim check flags an answer saved this fast as possible skimming.
FAST_SECONDS = 10.0
# The score compares the labels made first with the rest; the author labelled faster after 113.
SPEED_SPLIT = 113

# A checkpoint kind names the training step. Step 60 and step 100 both count as the middle stage,
# because the training runs saved different middle steps.
STAGE_OF_KIND = {
    "step10": "early",
    "step30": "peak",
    "step60": "middle",
    "step100": "middle",
    "step300": "late",
}
STAGES = ("early", "peak", "middle", "late")
# The quotas are read-only, so a function that takes them as a default value cannot change them.
QUOTAS = MappingProxyType({"early": 38, "peak": 38, "middle": 37, "late": 37})
RETEST_QUOTAS = MappingProxyType({"early": 8, "peak": 8, "middle": 7, "late": 7})

CLASS_OF_PANEL = {1.0: "trained", 0.5: "tie", 0.0: "reference"}

MetricRow = dict[str, str | int | float]
# A judge's letters for one pair: the trained rewrite shown as A, then shown as B.
Letters = tuple[str | None, str | None]

PRELIM_NOTE = """\
Note: with about 50 labels every figure above has a wide interval; read them as warnings only.
Agreement with the judges is never computed on a partial export: `score` runs only after all 150
labels are exported, and the retest comes some days after the last of them. The planned redo
rule (relabel all 150 if the retest kappa is below 0.4) was dropped on 2026-12-16."""

# The Label Studio page layout, which export copies to config.xml.
CONFIG_XML = Path(__file__).with_name("human_labels_config.xml")


@dataclass(frozen=True)
class Pair:
    """Store one judged pair: a trained rewrite, the starting model's rewrite, and GLM's class."""

    file: str
    row: int
    kind: str
    glm_class: str
    source: str
    rewrite: str
    reference: str

    @property
    def stage(self) -> str:
        """Return the training stage (early, peak, middle or late) of the checkpoint kind."""
        return STAGE_OF_KIND[self.kind]


@dataclass(frozen=True)
class Item:
    """Store one labelling item: a sampled pair, its opaque id, its weight and its trained side."""

    id: str
    pair: Pair
    weight: float
    trained_side: str
    retest_of: str | None = None

    def task(self) -> dict[str, dict[str, str]]:
        """Return the Label Studio task, which holds only the id and the three texts."""
        a, b = (self.pair.rewrite, self.pair.reference)
        if self.trained_side == "B":
            a, b = b, a
        # Not "source": Label Studio overwrites a task field of that name with the task JSON.
        return {"data": {"id": self.id, "original": self.pair.source, "a": a, "b": b}}

    def key_row(self) -> dict[str, str | int | float]:
        """Return the answer-key line that links the opaque id back to the judged pair."""
        row: dict[str, str | int | float] = {
            "id": self.id,
            "file": self.pair.file,
            "row": self.pair.row,
            "kind": self.pair.kind,
            "stage": self.pair.stage,
            "glm_class": self.pair.glm_class,
            "weight": self.weight,
            "trained_side": self.trained_side,
        }
        if self.retest_of is not None:
            row["retest_of"] = self.retest_of
        return row


@dataclass(frozen=True)
class Label:
    """Store the human answer for one Label Studio task, in terms of the sides A and B."""

    pref: str
    fact_a: bool
    fact_b: bool
    lead_time: float = math.nan
    created: str = ""


def input_files(pool_dir: Path) -> list[Path]:
    """Return the judged test input files in the pool folder, without their verdict files."""
    paths = pool_dir.glob("test-main-*.jsonl")
    return sorted(p for p in paths if not p.name.endswith(".verdicts.jsonl"))


def verdicts_path(input_path: Path) -> Path:
    """Return the path of the verdict file that sits beside an input file."""
    return input_path.with_name(input_path.stem + ".verdicts.jsonl")


def qwen_verdicts_path(input_path: Path) -> Path:
    """Return the path of the Qwen verdict file that sits beside an input file."""
    return input_path.with_name(input_path.stem + ".qwen.verdicts.jsonl")


# The verdict file of each judge, as a function of the input file it sits beside.
JUDGES = MappingProxyType({"glm": verdicts_path, "qwen": qwen_verdicts_path})


def glm_class(panel: object) -> str | None:
    """Map a two-order panel verdict to a GLM class, or return None when it is not parsed."""
    if panel is None:
        return None
    value = float(str(panel))
    if math.isnan(value):
        return None
    return CLASS_OF_PANEL[value]


def read_glm_classes(input_path: Path) -> dict[int, str | None]:
    """Read the verdict file of one input file and return the GLM class of each input row."""
    verdicts = _rows_before_torn_tail(verdicts_path(input_path))[0]
    return {int(v["row"]): glm_class(v["panel"]) for v in verdicts}


def load_pool(pool_dir: Path) -> list[Pair]:
    """Load every judged pair that has a parsed verdict, a non-empty rewrite and a known stage."""
    pool: list[Pair] = []
    for path in input_files(pool_dir):
        classes = read_glm_classes(path)
        for row, raw in enumerate(_jsonl(path)):
            cls = classes.get(row)
            if cls is None or raw["kind"] not in STAGE_OF_KIND or not str(raw["rewrite"]).strip():
                continue
            pool.append(
                Pair(
                    path.name,
                    row,
                    raw["kind"],
                    cls,
                    raw["source"],
                    raw["rewrite"],
                    raw["reference"],
                )
            )
    return pool


def strata(pool: Sequence[Pair]) -> dict[tuple[str, str], list[Pair]]:
    """Group the pool by (stage, GLM class)."""
    groups: dict[tuple[str, str], list[Pair]] = {}
    for pair in pool:
        groups.setdefault((pair.stage, pair.glm_class), []).append(pair)
    return groups


def sample_pairs(
    pool: Sequence[Pair], quotas: Mapping[str, int], rng: random.Random
) -> list[tuple[Pair, float]]:
    """Draw a stratified sample and return each pair with its sampling weight.

    Inside each stage, the draw takes one pair from each GLM class in turn, so the stage quota is
    split as evenly as the data allows. When a class runs out, the other classes fill the rest.
    A source paragraph that is already in the sample is skipped, so each source appears at most
    once. The weight of a pair is the stratum population size divided by the stratum sample size.
    """
    groups = strata(pool)
    used_sources: set[str] = set()
    sample: list[tuple[Pair, float]] = []
    for stage in STAGES:
        queues = {cls: list(groups.get((stage, cls), [])) for cls in CLASSES}
        for queue in queues.values():
            rng.shuffle(queue)
        chosen = _draw_round_robin(queues, quotas[stage], used_sources)
        for cls in CLASSES:
            population = len(groups.get((stage, cls), []))
            sample.extend((pair, population / len(chosen[cls])) for pair in chosen[cls])
    return sample


def _draw_round_robin(
    queues: Mapping[str, list[Pair]], needed: int, used_sources: set[str]
) -> dict[str, list[Pair]]:
    """Take pairs from the end of each class queue in turn until ``needed`` pairs are taken.

    A pair whose source is already in ``used_sources`` is thrown away, and each taken source is
    added to ``used_sources``. The queues must already be shuffled.
    """
    chosen: dict[str, list[Pair]] = {cls: [] for cls in queues}
    while needed > 0:
        progressed = False
        for cls, queue in queues.items():
            while queue and queue[-1].source in used_sources:
                queue.pop()
            if needed == 0 or not queue:
                continue
            pair = queue.pop()
            used_sources.add(pair.source)
            chosen[cls].append(pair)
            needed -= 1
            progressed = True
        if not progressed:
            raise ValueError("a stage has too few pairs with unused sources to fill its quota")
    return chosen


def new_id(rng: random.Random, taken: set[str]) -> str:
    """Return a new opaque id, "h" and six hexadecimal digits, that is not in ``taken``."""
    while True:
        candidate = f"h{rng.getrandbits(24):06x}"
        if candidate not in taken:
            taken.add(candidate)
            return candidate


def make_items(
    pool: Sequence[Pair],
    rng: random.Random,
    quotas: Mapping[str, int] = QUOTAS,
    retest_quotas: Mapping[str, int] = RETEST_QUOTAS,
) -> tuple[list[Item], list[Item]]:
    """Sample the main items and the retest items, each list in its own shuffled order.

    A retest item repeats a main item with a new id and with the sides swapped.
    """
    taken: set[str] = set()
    items = [
        Item(new_id(rng, taken), pair, weight, rng.choice(("A", "B")))
        for pair, weight in sample_pairs(pool, quotas, rng)
    ]
    retest: list[Item] = []
    for stage in STAGES:
        in_stage = [item for item in items if item.pair.stage == stage]
        for item in rng.sample(in_stage, retest_quotas[stage]):
            swapped = "B" if item.trained_side == "A" else "A"
            retest.append(Item(new_id(rng, taken), item.pair, item.weight, swapped, item.id))
    rng.shuffle(items)
    rng.shuffle(retest)
    return items, retest


def write_export(
    pool_dir: Path,
    out_dir: Path,
    seed: int,
    *,
    force: bool = False,
    quotas: Mapping[str, int] = QUOTAS,
    retest_quotas: Mapping[str, int] = RETEST_QUOTAS,
) -> tuple[list[Pair], list[Item], list[Item]]:
    """Sample the items and write tasks.json, retest.json, key.jsonl and config.xml."""
    key_path = out_dir / "key.jsonl"
    if key_path.exists() and not force:
        raise SystemExit(
            f"{key_path} already exists. The key must not change after labelling starts; "
            "pass --force only if no labels have been made yet."
        )
    pool = load_pool(pool_dir)
    items, retest = make_items(pool, random.Random(seed), quotas, retest_quotas)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, chosen in (("tasks.json", items), ("retest.json", retest)):
        text = json.dumps([item.task() for item in chosen], ensure_ascii=False, indent=1)
        (out_dir / name).write_text(text + "\n", encoding="utf-8", newline="\n")
    key_lines = [json.dumps(item.key_row()) + "\n" for item in [*items, *retest]]
    key_path.write_text("".join(key_lines), encoding="utf-8", newline="\n")
    layout = CONFIG_XML.read_text(encoding="utf-8")
    (out_dir / "config.xml").write_text(layout, encoding="utf-8", newline="\n")
    return pool, items, retest


def print_export_summary(pool: Sequence[Pair], items: Sequence[Item], out_dir: Path) -> None:
    """Print the population and sample size of each stratum; no item is shown on its own."""
    groups = strata(pool)
    print(f"{'stage':<7} {'class':<10} {'population':>10} {'sampled':>8}")
    for stage in STAGES:
        for cls in CLASSES:
            sampled = sum(1 for i in items if (i.pair.stage, i.pair.glm_class) == (stage, cls))
            print(f"{stage:<7} {cls:<10} {len(groups.get((stage, cls), [])):>10} {sampled:>8}")
    sources, files = len({i.pair.source for i in items}), len({i.pair.file for i in items})
    print(f"\n{len(items)} items, {sources} distinct sources, {files} input files represented.")
    print(f"Wrote the files to {out_dir}")


def read_labels(export_path: Path) -> dict[str, Label]:
    """Read a Label Studio JSON export and return the latest saved answer of each task.

    Cancelled (skipped) annotations are ignored. A task without a saved preference is left out.
    ``lead_time`` is the seconds Label Studio recorded for the answer, or NaN without one, and
    ``created`` the time the answer was first saved, or empty without one.
    """
    tasks: list[dict[str, Any]] = json.loads(export_path.read_text(encoding="utf-8"))
    labels: dict[str, Label] = {}
    for task in tasks:
        saved = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not saved:
            continue
        latest = max(
            saved,
            key=lambda a: (str(a.get("updated_at") or a.get("created_at") or ""), a.get("id", 0)),
        )
        choices = {
            r["from_name"]: r.get("value", {}).get("choices", []) for r in latest.get("result", [])
        }
        if choices.get("pref"):
            labels[task["data"]["id"]] = Label(
                choices["pref"][0],
                bool(choices.get("fact_a")),
                bool(choices.get("fact_b")),
                float(latest.get("lead_time") or math.nan),
                str(latest.get("created_at") or ""),
            )
    return labels


def read_key(key_path: Path) -> dict[str, dict[str, Any]]:
    """Read the answer key and index it by item id."""
    return {row["id"]: row for row in _jsonl(key_path)}


def human_class(label: Label, trained_side: str) -> str:
    """Map a human answer about the sides A and B to a class about trained and reference."""
    if label.pref == "Tie":
        return "tie"
    return "trained" if label.pref == trained_side else "reference"


def check_glm_classes(key: Mapping[str, Mapping[str, Any]], pool_dir: Path) -> None:
    """Re-read each GLM class from the verdict files and stop if the key disagrees with it."""
    by_file: dict[str, dict[int, str | None]] = {}
    for item_id, row in key.items():
        if row["file"] not in by_file:
            by_file[row["file"]] = read_glm_classes(pool_dir / row["file"])
        found = by_file[row["file"]].get(int(row["row"]))
        if found != row["glm_class"]:
            raise ValueError(
                f"item {item_id}: the key says {row['glm_class']}, the verdict file says {found}"
            )


def _row(
    metric: str, group: str, n: int, value: float, ci: tuple[float, float] | None = None
) -> MetricRow:
    """Build one output table row; a missing interval becomes NaN, which the CSV leaves empty."""
    low, high = ci if ci is not None else (math.nan, math.nan)
    return {
        "metric": metric,
        "group": group,
        "n": n,
        "value": value,
        "ci_low": low,
        "ci_high": high,
    }


def _stat_row(
    metric: str,
    group: str,
    first: NDArray[np.int_],
    second: NDArray[np.int_],
    statistic: Statistic,
    seed: int,
) -> MetricRow:
    """Build one row with a statistic of two label arrays and its 95% bootstrap interval."""
    ci = bootstrap_ci(first, second, statistic, seed)
    return _row(metric, group, int(first.size), statistic(first, second), ci)


def _codes(classes: Sequence[str]) -> NDArray[np.int_]:
    """Code class names as 0, 1 and 2 in ``CLASSES`` order."""
    return np.array([CLASSES.index(c) for c in classes], dtype=np.int_)


def _overall_rows(
    h: NDArray[np.int_], g: NDArray[np.int_], weights: NDArray[np.float64], seed: int
) -> list[MetricRow]:
    """Compute agreement and both kappas with 95% intervals, and the reweighted agreement."""
    n = int(h.size)

    def weighted(a: NDArray[np.int_], b: NDArray[np.int_]) -> float:
        return cohen_kappa(a, b, linear=True)

    reweighted = float((weights * (h == g)).sum() / weights.sum()) if n else math.nan
    return [
        _row("agreement", "all", n, agreement(h, g), bootstrap_ci(h, g, agreement, seed)),
        _row("kappa", "all", n, cohen_kappa(h, g), bootstrap_ci(h, g, cohen_kappa, seed)),
        _row("weighted_kappa", "all", n, weighted(h, g), bootstrap_ci(h, g, weighted, seed)),
        _row("reweighted_agreement", "all", n, reweighted),
    ]


def _tie_rows(h: NDArray[np.int_], g: NDArray[np.int_]) -> list[MetricRow]:
    """Compute the figures that leave out ties, and the 3 x 3 table (rows human, columns GLM)."""
    tie = CLASSES.index("tie")
    no_tie = (h != tie) & (g != tie)
    rows = [
        _row("agreement_without_ties", "all", int(no_tie.sum()), agreement(h[no_tie], g[no_tie]))
    ]
    glm_decided = g != tie
    hd, gd = h[glm_decided], g[glm_decided]
    rows.append(_row("agreement_glm_split_dropped", "all", int(hd.size), agreement(hd, gd)))
    rows.append(_row("kappa_glm_split_dropped", "all", int(hd.size), cohen_kappa(hd, gd)))
    for i, human_cls in enumerate(CLASSES):
        for j, glm_cls in enumerate(CLASSES):
            count = int(((h == i) & (g == j)).sum())
            rows.append(_row("confusion", f"human={human_cls},glm={glm_cls}", h.size, count))
    return rows


def _stage_rows(
    h: NDArray[np.int_], g: NDArray[np.int_], stages: NDArray[np.str_], flags: NDArray[np.bool_]
) -> list[MetricRow]:
    """Compute agreement and kappa per stage, and the "gets a fact wrong" shares per stage."""
    rows: list[MetricRow] = []
    for stage in (*STAGES, "all"):
        mask = stages == stage if stage != "all" else np.ones(h.size, dtype=bool)
        count = int(mask.sum())
        if stage != "all":
            rows.append(_row("agreement", stage, count, agreement(h[mask], g[mask])))
            rows.append(_row("kappa", stage, count, cohen_kappa(h[mask], g[mask])))
        trained_share = float(flags[mask, 0].mean()) if count else math.nan
        reference_share = float(flags[mask, 1].mean()) if count else math.nan
        # The human's win share of the trained rewrite, with no judge: a tie counts half a win.
        win_share = float((1.0 - h[mask] / 2.0).mean()) if count else math.nan
        rows.append(_row("fact_wrong_share_trained", stage, count, trained_share))
        rows.append(_row("fact_wrong_share_reference", stage, count, reference_share))
        rows.append(_row("human_win_share_trained", stage, count, win_share))
    return rows


def compute_scores(
    human: Sequence[str],
    glm: Sequence[str],
    stages: Sequence[str],
    weights: Sequence[float],
    fact_flags: Sequence[tuple[bool, bool]],
    seed: int = SEED,
) -> list[MetricRow]:
    """Compute every agreement figure for human and GLM classes of the same items.

    ``fact_flags`` holds, for each item, whether the human flagged the trained rewrite and whether
    the human flagged the reference rewrite as getting a fact wrong.
    """
    h, g = _codes(human), _codes(glm)
    flags = np.asarray(fact_flags, dtype=bool).reshape(-1, 2)
    return [
        *_overall_rows(h, g, np.asarray(weights, dtype=float), seed),
        *_tie_rows(h, g),
        *_stage_rows(h, g, np.asarray(stages, dtype=str), flags),
    ]


def _fact_flags(label: Label, trained_side: str) -> tuple[bool, bool]:
    """Return whether the trained rewrite and whether the reference rewrite were flagged."""
    if trained_side == "A":
        return label.fact_a, label.fact_b
    return label.fact_b, label.fact_a


def _retest_rows(
    key: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, Label],
    retest_path: Path,
    seed: int = SEED,
) -> list[MetricRow]:
    """Compare each retest answer with the first answer to the same pair.

    The 95% intervals resample the retest pairs. With 30 pairs they are wide. The last row is
    the median seconds per retest answer.
    """
    retest_labels = read_labels(retest_path)
    pairs = [
        (
            human_class(labels[row["retest_of"]], key[row["retest_of"]]["trained_side"]),
            human_class(retest_labels[i], row["trained_side"]),
        )
        for i, row in key.items()
        if "retest_of" in row and i in retest_labels and row["retest_of"] in labels
    ]
    first, second = _codes([p[0] for p in pairs]), _codes([p[1] for p in pairs])
    seconds = np.array([label.lead_time for label in retest_labels.values()], dtype=float)
    seconds = seconds[~np.isnan(seconds)]
    return [
        _stat_row("retest_agreement", "retest", first, second, agreement, seed),
        _stat_row("retest_kappa", "retest", first, second, cohen_kappa, seed),
        _row("median_seconds", "retest", int(seconds.size), _median(seconds)),
    ]


def read_judge_letters(verdict_path: Path) -> dict[int, Letters]:
    """Read a one-judge verdict file and return the judge's two letters for each input row.

    The first letter answers with the trained rewrite shown as A, the second with it shown as B;
    a letter is None when the answer had no readable verdict. The judge's name is not checked,
    because the API may report another name than the one the judge was called with. A missing
    file gives no rows, and a torn last line (a judge run still writing) is skipped, so a judge
    that has not finished leaves rows out instead of stopping the score.
    """
    letters: dict[int, Letters] = {}
    for verdict in _rows_before_torn_tail(verdict_path)[0]:
        answers = list(verdict["verdicts"].values())
        if len(answers) != 1:
            raise ValueError(f"{verdict_path}: row {verdict['row']} has {len(answers)} judges")
        first, second = answers[0]
        letters[int(verdict["row"])] = (first, second)
    return letters


def item_letters(
    key_rows: Sequence[Mapping[str, Any]], pool_dir: Path, path_of: Callable[[Path], Path]
) -> list[Letters | None]:
    """Return a judge's letters for each key row, or None where the judge has no verdict yet.

    ``path_of`` maps an input file to the judge's verdict file beside it.
    """
    files: dict[str, dict[int, Letters]] = {}
    found: list[Letters | None] = []
    for row in key_rows:
        if row["file"] not in files:
            files[row["file"]] = read_judge_letters(path_of(pool_dir / row["file"]))
        found.append(files[row["file"]].get(int(row["row"])))
    return found


def order_codes(letters: Sequence[Letters | None]) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Code the two orders of each fully read verdict as trained (0) or reference (2).

    Order one shows the trained rewrite as A, order two as B. A verdict with a missing letter is
    left out.
    """
    read = [pair for pair in letters if pair is not None and None not in pair]
    first = _codes(["trained" if a == "A" else "reference" for a, _ in read])
    second = _codes(["trained" if b == "B" else "reference" for _, b in read])
    return first, second


def order_rows(
    judge: str, letters: Sequence[Letters | None], seed: int, items: str = "main"
) -> list[MetricRow]:
    """Compute how often a judge picks the same rewrite in both orders, and the kappa of the two.

    This is the judge's own consistency, the nearest thing it has to a retest. A judge that
    always picks one position scores agreement 0 and kappa 0. ``items`` names the item set in
    the group column when it is not the main items.
    """
    first, second = order_codes(letters)
    group = judge if items == "main" else f"{judge},{items}"
    return [
        _stat_row("order_agreement", group, first, second, agreement, seed),
        _stat_row("order_kappa", group, first, second, cohen_kappa, seed),
    ]


def letters_class(letters: Letters | None) -> str | None:
    """Map a judge's two letters to a class, or return None when a letter is missing."""
    return None if letters is None else glm_class(llm.win_score(*letters))


def three_way_rows(
    human: Sequence[str], glm: Sequence[str], qwen: Sequence[str | None], seed: int
) -> list[MetricRow]:
    """Compute the human-GLM, human-Qwen and GLM-Qwen kappas on the items Qwen has judged.

    Qwen may still be judging, so a note says how many items the three kappas cover.
    """
    have = [i for i, cls in enumerate(qwen) if cls is not None]
    if len(have) < len(qwen):
        print(f"Note: Qwen verdicts cover {len(have)} of {len(qwen)} labelled main items.")
    h, g = _codes([human[i] for i in have]), _codes([glm[i] for i in have])
    q = _codes([str(qwen[i]) for i in have])
    pairs = (("human-glm", h, g), ("human-qwen", h, q), ("glm-qwen", g, q))
    return [_stat_row("kappa_three_way", group, a, b, cohen_kappa, seed) for group, a, b in pairs]


def judge_cluster_hint(rows: Sequence[MetricRow], margin: float = HINT_MARGIN) -> str | None:
    """Return a hint when GLM and Qwen agree with each other far more than with the human."""
    kappa = {str(r["group"]): float(r["value"]) for r in rows if r["metric"] == "kappa_three_way"}
    judges = kappa.get("glm-qwen", math.nan)
    human = [v for g, v in kappa.items() if g.startswith("human-") and not math.isnan(v)]
    if math.isnan(judges) or not human or judges - max(human) < margin:
        return None
    return (
        f"Hint, not proof: GLM and Qwen agree with each other (kappa {judges:.2f}) far more than "
        f"either agrees with the human (at most {max(human):.2f}). The judges may share a bias, "
        "or the human labels may be noisy; these figures cannot tell which."
    )


def ceiling_rows(rows: Sequence[MetricRow]) -> list[MetricRow]:
    """Return the rough bound sqrt(rel_human * rel_judge) on each human-judge kappa.

    ``rel_human`` is the retest kappa and ``rel_judge`` the judge's order kappa on the main
    items. The bound is the classical attenuation ceiling for correlations; for a kappa, with
    three classes on the human side and two orders on the judge side, it is only a rough guide.
    It is NaN when a reliability is missing or not positive.
    """
    value = {(r["metric"], r["group"]): r for r in rows}
    retest = value.get(("retest_kappa", "retest"))
    if retest is None:
        return []
    out = []
    for judge in JUDGES:
        order = value.get(("order_kappa", judge))
        if order is None:
            continue
        rel_human, rel_judge = float(retest["value"]), float(order["value"])
        positive = rel_human > 0 and rel_judge > 0
        bound = math.sqrt(rel_human * rel_judge) if positive else math.nan
        out.append(_row("kappa_ceiling_rough", f"human-{judge}", int(retest["n"]), bound))
    return out


def _judge_rows(
    key: Mapping[str, Mapping[str, Any]],
    main_rows: Sequence[Mapping[str, Any]],
    pool_dir: Path,
    seed: int,
    with_retest: bool,
) -> list[MetricRow]:
    """Compute each judge's order consistency on the main items and on the retest pairs."""
    rows: list[MetricRow] = []
    retest_rows = [row for row in key.values() if "retest_of" in row]
    for judge, path_of in JUDGES.items():
        rows += order_rows(judge, item_letters(main_rows, pool_dir, path_of), seed)
        if with_retest:
            letters = item_letters(retest_rows, pool_dir, path_of)
            rows += order_rows(judge, letters, seed, "retest_pairs")
    return rows


def entity_drop(source: str, rewrite: str) -> bool:
    """Return whether the entity guard (guard 2) finds a source entity missing from the rewrite.

    This is ``rewards.GUARDS["entities"] < 1``, written with ``metrics`` so that the script does
    not load torch. The match is exact on lower-cased spaCy entities, so a reworded name counts as
    dropped: the flag is a rough signal, not a gold fact check.
    """
    return m.recall(m.entities(rewrite), m.entities(source)) < 1.0


def _share(flags: NDArray[np.bool_]) -> float:
    """Return the share of True values, or NaN with no values."""
    return float(flags.mean()) if flags.size else math.nan


def _flag_codes(flags: NDArray[np.bool_]) -> NDArray[np.int_]:
    """Code yes and no as 0 and 2; the plain kappa only asks whether two codes match."""
    return np.where(flags, 0, 2).astype(np.int_)


def fact_audit_rows(
    ticks: NDArray[np.bool_],
    drops: NDArray[np.bool_],
    seed: int,
    sides: Sequence[str] = ("trained", "reference"),
) -> list[MetricRow]:
    """Compare the human "gets a fact wrong" ticks with the entity check, per side and pooled.

    ``ticks`` and ``drops`` hold one row per item and one column per side, in ``sides`` order.
    The tick rate given an entity drop is a rough recall, and the tick rate without one a rough
    false-alarm rate: a tick can also mark a changed or added fact, or a dropped fact that is not
    a named entity, which the entity check cannot see.
    """
    rows: list[MetricRow] = []
    groups = [(side, [i]) for i, side in enumerate(sides)] + [("all", list(range(ticks.shape[1])))]
    for group, cols in groups:
        t, d = ticks[:, cols].ravel(), drops[:, cols].ravel()
        tc, dc = _flag_codes(t), _flag_codes(d)
        rows += [
            _row("fact_tick_rate_entity_drop", group, int(d.sum()), _share(t[d])),
            _row("fact_tick_rate_no_entity_drop", group, int((~d).sum()), _share(t[~d])),
            _row("fact_ticks_without_entity_drop", group, int(t.sum()), _share(~d[t])),
            _stat_row("fact_entity_kappa", group, tc, dc, cohen_kappa, seed),
        ]
    return rows


def pair_texts(key_rows: Sequence[Mapping[str, Any]], pool_dir: Path) -> list[tuple[str, str, str]]:
    """Return the source, the trained rewrite and the reference rewrite of each key row."""
    files: dict[str, list[dict[str, Any]]] = {}
    texts = []
    for row in key_rows:
        if row["file"] not in files:
            files[row["file"]] = list(_jsonl(pool_dir / row["file"]))
        raw = files[row["file"]][int(row["row"])]
        texts.append((str(raw["source"]), str(raw["rewrite"]), str(raw["reference"])))
    return texts


def _main_columns(
    key: Mapping[str, Mapping[str, Any]], labels: Mapping[str, Label]
) -> tuple[list[str], list[str], list[str], list[float], list[tuple[bool, bool]]]:
    """Return the human class, GLM class, stage, weight and fact flags of each labelled main item.

    A main item is an item that is not a retest repeat. Main items without a saved label are left
    out, and a note says how many.
    """
    human, glm, stages, weights, flags = [], [], [], [], []
    missing = 0
    for item_id, row in key.items():
        if "retest_of" in row:
            continue
        if item_id not in labels:
            missing += 1
            continue
        human.append(human_class(labels[item_id], row["trained_side"]))
        glm.append(str(row["glm_class"]))
        stages.append(str(row["stage"]))
        weights.append(float(row["weight"]))
        flags.append(_fact_flags(labels[item_id], row["trained_side"]))
    if missing:
        print(f"Note: {missing} main items have no saved label and are left out.")
    return human, glm, stages, weights, flags


def speed_rows(
    labels: Mapping[str, Label], main_rows: Sequence[Mapping[str, Any]], first: int = SPEED_SPLIT
) -> list[MetricRow]:
    """Compare the first ``first`` labels with the rest, in the order they were first saved.

    For each part: the median seconds per label, the counts of the answers A, B and Tie, and the
    share of trained rewrites marked as getting a fact wrong. Fisher's exact test compares that
    share between the parts.
    """
    made = sorted(main_rows, key=lambda row: labels[row["id"]].created)
    rows: list[MetricRow] = []
    marks: list[list[int]] = []
    for group, part in ((f"first_{first}", made[:first]), (f"after_{first}", made[first:])):
        answers = [labels[row["id"]] for row in part]
        seconds = np.array([a.lead_time for a in answers], dtype=float)
        seconds = seconds[~np.isnan(seconds)]
        prefs = [a.pref for a in answers]
        flags = np.array(
            [_fact_flags(a, row["trained_side"])[0] for a, row in zip(answers, part, strict=True)],
            dtype=bool,
        )
        rows.append(_row("median_seconds", group, int(seconds.size), _median(seconds)))
        rows += [
            _row("answers", f"{group},{p}", len(part), prefs.count(p)) for p in ("A", "B", "Tie")
        ]
        rows.append(_row("fact_wrong_share_trained", group, len(part), _share(flags)))
        marks.append([int(flags.sum()), int((~flags).sum())])
    p_value = float(fisher_exact(marks).pvalue)
    rows.append(
        _row("fact_wrong_trained_fisher_p", f"first_{first}-vs-after_{first}", len(made), p_value)
    )
    return rows


def score_labels(
    export_path: Path,
    key_path: Path,
    pool_dir: Path,
    retest_path: Path | None = None,
    seed: int = SEED,
    drop: Callable[[str, str], bool] = entity_drop,
) -> list[MetricRow]:
    """Join the labels, the key and the judge verdicts, and compute every agreement figure.

    The Qwen verdicts may be incomplete while Qwen is still judging; the Qwen figures then use
    the items it has judged.

    ``drop`` flags a rewrite that drops a fact of the source; the fact-box audit compares the
    human ticks with it. The plan never compares a partial export with a judge, so a main item
    without a saved label stops the score; the ``prelim`` subcommand checks a partial export.
    """
    key = read_key(key_path)
    check_glm_classes(key, pool_dir)
    labels = read_labels(export_path)
    unlabelled = sum(1 for i, row in key.items() if "retest_of" not in row and i not in labels)
    if unlabelled:
        raise SystemExit(
            f"{unlabelled} main items have no saved label. Judge agreement runs only on the full "
            "export; use the prelim subcommand on a partial one."
        )
    columns = _main_columns(key, labels)
    rows = compute_scores(*columns, seed)
    if retest_path is not None:
        rows.extend(_retest_rows(key, labels, retest_path, seed))
    main_rows = [row for i, row in key.items() if "retest_of" not in row and i in labels]
    rows.extend(_judge_rows(key, main_rows, pool_dir, seed, retest_path is not None))
    qwen = [letters_class(x) for x in item_letters(main_rows, pool_dir, qwen_verdicts_path)]
    rows.extend(three_way_rows(columns[0], columns[1], qwen, seed))
    rows.extend(ceiling_rows(rows))
    drops = [(drop(s, t), drop(s, r)) for s, t, r in pair_texts(main_rows, pool_dir)]
    ticks = np.asarray(columns[4], dtype=bool).reshape(-1, 2)
    rows.extend(fact_audit_rows(ticks, np.asarray(drops, dtype=bool).reshape(-1, 2), seed))
    rows.extend(speed_rows(labels, main_rows))
    return rows


def read_tasks(tasks_path: Path) -> dict[str, dict[str, str]]:
    """Read the tasks file that was imported into Label Studio and index its texts by item id."""
    tasks: list[dict[str, dict[str, str]]] = json.loads(tasks_path.read_text(encoding="utf-8"))
    return {task["data"]["id"]: task["data"] for task in tasks}


def _side_rows(prefs: Sequence[str]) -> list[MetricRow]:
    """Return the tie rate, and the share of A among non-ties with its exact binomial test.

    The sides are random, so a strong lean to one side means inattention. The interval of the
    share is the exact (Clopper-Pearson) 95% interval.
    """
    a, decided = prefs.count("A"), prefs.count("A") + prefs.count("B")
    tie_rate = prefs.count("Tie") / len(prefs) if prefs else math.nan
    rows = [_row("tie_rate", "prelim", len(prefs), tie_rate)]
    if not decided:
        return [
            *rows,
            _row("side_a_share", "non_ties", 0, math.nan),
            _row("side_bias_p_value", "non_ties", 0, math.nan),
        ]
    test = binomtest(a, decided)
    ci = test.proportion_ci()
    return [
        *rows,
        _row("side_a_share", "non_ties", decided, a / decided, (float(ci.low), float(ci.high))),
        _row("side_bias_p_value", "non_ties", decided, float(test.pvalue)),
    ]


def prelim_rows(
    labels: Mapping[str, Label],
    tasks: Mapping[str, Mapping[str, str]],
    seed: int = SEED,
    drop: Callable[[str, str], bool] = entity_drop,
) -> list[MetricRow]:
    """Compute the judge-free checks on a partial export of the main items.

    Uses only the labels and the texts on screen, never the key or a judge verdict: the time per
    item, the tie rate, the share of A among non-ties, and the fact boxes against the entity
    check on sides A and B.
    """
    items = [(tasks[i], label) for i, label in labels.items() if i in tasks]
    seconds = np.array([label.lead_time for _, label in items], dtype=float)
    seconds = seconds[~np.isnan(seconds)]
    rows = [
        _row("labelled_items", "prelim", len(items), len(items)),
        _row("median_seconds", "prelim", int(seconds.size), _median(seconds)),
        _row("share_under_10_seconds", "prelim", int(seconds.size), _share(seconds < FAST_SECONDS)),
        *_side_rows([label.pref for _, label in items]),
    ]
    ticks = np.array([(label.fact_a, label.fact_b) for _, label in items], dtype=bool)
    drops = np.array(
        [(drop(t["original"], t["a"]), drop(t["original"], t["b"])) for t, _ in items], dtype=bool
    )
    rows += fact_audit_rows(ticks.reshape(-1, 2), drops.reshape(-1, 2), seed, sides=())
    return rows


def _median(values: NDArray[np.float64]) -> float:
    """Return the median, or NaN with no values."""
    return float(np.median(values)) if values.size else math.nan


def print_scores(rows: Sequence[MetricRow]) -> None:
    """Print the score table to standard output."""
    print(f"{'metric':<28} {'group':<28} {'n':>4} {'value':>8} {'95% CI':>18}")
    for row in rows:
        low, high = float(row["ci_low"]), float(row["ci_high"])
        ci = "" if math.isnan(low) else f"[{low:6.3f}, {high:6.3f}]"
        value = float(row["value"])
        shown = f"{int(value):>8}" if row["metric"] == "confusion" else f"{value:8.3f}"
        print(f"{row['metric']!s:<28} {row['group']!s:<28} {int(row['n']):>4} {shown} {ci:>18}")


def main() -> None:
    """Parse the command line and run the export, score or prelim subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Sample the blind pairs and write the labelling files.")
    export.add_argument("--seed", type=int, default=SEED, help="Seed of the random sample.")
    export.add_argument("--out", type=Path, default=OUT_DIR, help="Folder for the output files.")
    export.add_argument("--pool", type=Path, default=POOL_DIR, help="Folder of judged test files.")
    export.add_argument("--force", action="store_true", help="Overwrite an existing key.jsonl.")
    score = sub.add_parser("score", help="Score a Label Studio export against the GLM verdicts.")
    score.add_argument("export", type=Path, help="Label Studio JSON export of the main items.")
    score.add_argument("--retest", type=Path, help="Label Studio JSON export of the retest items.")
    score.add_argument("--key", type=Path, default=OUT_DIR / "key.jsonl", help="Answer key.")
    score.add_argument("--pool", type=Path, default=POOL_DIR, help="Folder of judged test files.")
    score.add_argument(
        "--out", type=Path, default=OUT_DIR / "agreement.csv", help="Destination CSV path."
    )
    score.add_argument("--seed", type=int, default=SEED, help="Seed of the bootstrap.")
    prelim = sub.add_parser("prelim", help="Check a partial export without any judge verdict.")
    prelim.add_argument("export", type=Path, help="Label Studio JSON export, complete or not.")
    prelim.add_argument(
        "--tasks", type=Path, default=OUT_DIR / "tasks.json", help="Imported tasks file."
    )
    prelim.add_argument(
        "--out", type=Path, default=OUT_DIR / "prelim.csv", help="Destination CSV path."
    )
    prelim.add_argument("--seed", type=int, default=SEED, help="Seed of the bootstrap.")
    args = parser.parse_args()

    if args.command == "export":
        pool, items, _ = write_export(args.pool, args.out, args.seed, force=args.force)
        print_export_summary(pool, items, args.out)
    elif args.command == "prelim":
        rows = prelim_rows(read_labels(args.export), read_tasks(args.tasks), args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.out, rows)
        print_scores(rows)
        print(f"\n{PRELIM_NOTE}\n\nWrote {len(rows)} rows to {args.out}")
    else:
        rows = score_labels(args.export, args.key, args.pool, args.retest, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.out, rows)
        print_scores(rows)
        if (hint := judge_cluster_hint(rows)) is not None:
            print(f"\n{hint}")
        print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
