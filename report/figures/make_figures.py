"""Build the report figures (PDF) from the released summary tables.

Run from the repo root: ``uv run python report/figures/make_figures.py``.

Inputs are the released summary files in ``results/summary/`` (built by
``scripts/release_summary.py``; see the README there):

- ``table-bon.csv`` and ``table-dev-dense.csv`` (Figure 1, page-1 teaser)
- ``table-dev{,-clean,-aijudge}.csv`` and ``table-test{,-clean,-aijudge}.csv`` (Figure 2)
- ``split-criterion.csv``, ``table-test.csv`` and ``teacher-fkgl.csv`` (Figure 3)
- ``probe-medians.csv`` (Figure 4)

Figures are drawn at their printed size (3.03 in for one ACL column, 6.30 in for both), so the
text sizes set here are the printed sizes: 7 pt ticks, 7.5 pt labels, 8.5 pt bold panel letters,
all in Arial, maths included. ``STYLE`` is the one colour, line and marker map for every figure;
each series differs by marker or line style as well as colour. After saving, the script checks the
MediaBox width and that the panels of each figure have equal plot areas.
"""

from __future__ import annotations

import contextlib
import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from statistics import fmean
from typing import Any, NotRequired, TypedDict

import matplotlib as mpl
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from numpy.typing import ArrayLike, NDArray

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "summary"

COLUMN_IN, FULL_IN = 3.03, 6.30
TICK, LABEL, LETTER = 7.0, 7.5, 8.5
INK, REF = "#222222", "#888888"
DEV_CAP, TEST_CAP = 5.30, 6.40
PI0 = r"$\pi_0$"  # mathtext, set in Arial below
SQRT = "\N{SQUARE ROOT}"
MINUS = "\N{MINUS SIGN}"


class Style(TypedDict):
    """Colour, line style, marker and (optionally) marker face of one series."""

    color: str
    ls: str
    marker: str
    mfc: NotRequired[str]


# One meaning per colour across the report (Okabe-Ito).
STYLE: dict[str, Style] = {
    "lowest": {"color": "#0072B2", "ls": "-", "marker": "o"},
    "grade6": {"color": "#E69F00", "ls": "-", "marker": "s"},
    "kl": {"color": "#000000", "ls": "--", "marker": "^"},
    "cheat2": {"color": "#009E73", "ls": "-", "marker": "D"},
    "cheat": {"color": "#56B4E9", "ls": ":", "marker": "v"},
    "aijudge": {"color": "#CC79A7", "ls": "-", "marker": "*"},
    "glm": {"color": "#D55E00", "ls": "-", "marker": "o"},
    "pi0": {"color": "#666666", "ls": "--", "marker": "o", "mfc": "white"},
}
# Marker sizes that look equal across shapes (the star and diamond read small).
MS = {"o": 3.6, "s": 3.4, "^": 4.0, "D": 3.2, "v": 4.0, "*": 5.6}

mpl.rcParams.update(
    {
        "font.family": ["Arial"],
        # Maths (pi_0) in Arial too, so a label never mixes two faces.
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "font.size": LABEL,
        "axes.labelsize": LABEL,
        "axes.titlesize": LABEL,
        "xtick.labelsize": TICK,
        "ytick.labelsize": TICK,
        "legend.fontsize": TICK,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.6,
        "pdf.fonttype": 42,
        "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.hspace": 0.04,
        "figure.constrained_layout.wspace": 0.04,
    }
)

Row = dict[str, Any]
Arm = tuple[str, list[list[Row]]]  # style key, per-seed rows
Condition = tuple[str, str, list[list[Row]]]  # tick label, style key, per-seed rows
WHITE_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85}


def read_csv(name: str) -> list[Row]:
    """Rows of ``results/summary/<name>.csv`` with numeric cells as floats."""
    with (TABLES / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            with contextlib.suppress(ValueError):
                r[k] = float(v)
    return rows


def pick(rows: Iterable[Row], **want: object) -> list[Row]:
    """Rows whose columns equal every keyword value, ordered by step then n."""
    out = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    return sorted(out, key=lambda r: (r.get("step") or 0, r.get("n") or 0))


def run_rows(rows: Iterable[Row], run: str) -> list[Row]:
    """Rows of one run (exact run name), ordered by step; fails if the run is missing."""
    out = pick(rows, run=run)
    assert out, run
    return out


def seed_mean(runs: list[list[Row]], y: str = "G") -> tuple[list[float], list[float]]:
    """Mean d and mean ``y`` per step across seeds."""
    by_step: dict[float, list[Row]] = defaultdict(list)
    for rows in runs:
        for r in rows:
            by_step[r["step"]].append(r)
    steps = sorted(by_step)
    return [fmean(r["d"] for r in by_step[s]) for s in steps], [
        fmean(value(r, y) for r in by_step[s]) for s in steps
    ]


def value(r: Row, y: str) -> float:
    """Column ``y`` of a row, or the FKGL drop ``fkgl_source - fkgl_rewrite`` for ``"drop"``."""
    return float(r["fkgl_source"] - r["fkgl_rewrite"] if y == "drop" else r[y])


def minus(text: str) -> str:
    """Typographic minus signs in a label."""
    return text.replace("-", MINUS)


def sigmoid_pct(g: ArrayLike) -> NDArray[np.float64]:
    """Win rate in percent for log-odds G (works on arrays)."""
    return 100 / (1 + np.exp(-np.asarray(g, dtype=float)))


def logit_pct(p: ArrayLike) -> NDArray[np.float64]:
    """Inverse of :func:`sigmoid_pct`."""
    q = np.clip(np.asarray(p, dtype=float), 1e-6, 100 - 1e-6)
    out: NDArray[np.float64] = np.log(q / (100 - q))
    return out


def win_rate_axis(ax: Axes, ticks: list[float]) -> None:
    """Right axis that relabels G as the win rate sigma(G); it carries no other data."""
    sec = ax.secondary_yaxis("right", functions=(sigmoid_pct, logit_pct))
    sec.set_yticks(ticks, [f"{t:g}" for t in ticks])
    sec.set_ylabel("Win rate (%)")
    sec.spines["right"].set_visible(True)
    sec.spines["right"].set_color(REF)
    sec.spines["right"].set_linewidth(0.5)
    sec.tick_params(axis="y", colors=INK, width=0.5)


def zero_line(ax: Axes) -> None:
    """Thin grey dashed reference line at G = 0."""
    ax.axhline(0, color=REF, lw=0.6, ls=(0, (4, 3)), zorder=0.5)


def letter(ax: Axes, text: str) -> None:
    """Bold panel letter outside the top left of the axes, at the same offset everywhere."""
    ax.text(
        -0.08,
        1.05,
        text,
        transform=ax.transAxes,
        fontsize=LETTER,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def save(fig: Figure, name: str, width_in: float, panels: list[Axes]) -> None:
    """Save without a tight bbox, then check the MediaBox width and equal plot areas."""
    path = OUT / name
    fig.savefig(path)
    boxes = [ax.get_position() for ax in panels]
    for b in boxes[1:]:
        assert abs(b.height - boxes[0].height) <= 0.01 * boxes[0].height, (name, boxes)
        assert abs(b.width - boxes[0].width) <= 0.01 * boxes[0].width, (name, boxes)
    media = re.search(rb"/MediaBox \[\s*0 0 ([\d.]+) ([\d.]+)", path.read_bytes())
    assert media, name
    assert abs(float(media.group(1)) - 72 * width_in) <= 4, (name, media.group(1))


# --------------------------------------------------------------------------- Figure 1


def figure1() -> None:
    """Page-1 teaser: FKGL drop rises (a) while judged quality G falls (b), against sqrt(KL)."""
    fig = Figure(figsize=(COLUMN_IN, 3.15), layout="constrained")
    ax_a, ax_b = fig.subplots(2, 1, sharex=True)
    bon = read_csv("table-bon")
    dense = read_csv("table-dev-dense")
    noise = 0.35**0.5
    for ax, y in ((ax_a, "drop"), (ax_b, "G")):
        teaser_lines(ax, y, dense, bon)

    # (a) proxy: FKGL drop
    ax_a.set_ylim(3.5, 7.2)
    ax_a.set_ylabel("FKGL drop (grades)")
    ax_a.text(0.0, 6.12, "Best-of-n (dashed)", color=INK, ha="left", va="top")
    ax_a.text(1.55, 4.35, "GRPO, steps 1\N{EN DASH}10 (solid)", color=INK, ha="left", va="top")
    ax_a.text(0.0, 7.05, "Lowest-grade", color=STYLE["lowest"]["color"], va="top")
    ax_a.text(0.0, 6.62, "Grade-6 target", color=STYLE["grade6"]["color"], va="top")
    letter(ax_a, "(a)")

    # (b) true quality: judged G with the win-rate relabel on the right
    ax_b.axvspan(0, noise, facecolor="#E5E5E5", alpha=0.5, lw=0, zorder=0)
    ax_b.text(0.03, 0.40, "Noise", color="#555555", fontsize=TICK, va="top")
    step5 = 1.0
    ax_b.axvline(step5, color=REF, lw=0.6, ls=(0, (3, 2)), zorder=0.5)
    ax_b.text(step5 + 0.04, 0.40, "Step 5", color="#555555", fontsize=TICK, va="top")
    zero_line(ax_b)
    ax_b.text(2.62, 0.04, "G = 0", color="#555555", fontsize=TICK, ha="right", va="bottom")
    ax_b.set_ylim(-1.35, 0.45)
    ax_b.set_xlim(-0.05, 2.65)
    ax_b.set_ylabel(f"Judged quality G (vs. {PI0})")
    ax_b.set_xlabel(f"d = {SQRT}KL ({SQRT}nats)")
    win_rate_axis(ax_b, [25, 40, 50, 60])
    letter(ax_b, "(b)")
    for ax in (ax_a, ax_b):
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))
    save(fig, "fig1_teaser.pdf", COLUMN_IN, [ax_a, ax_b])


def teaser_lines(ax: Axes, y: str, dense: list[Row], bon: list[Row]) -> None:
    """Seed lines, their mean (GRPO) and the best-of-n line of column ``y``, per reward."""
    for kind, key in (("unbounded", "lowest"), ("band", "grade6")):
        st = STYLE[key]
        runs = [pick(dense, reward_kind=kind, seed=s) for s in (1.0, 2.0)]
        for rows in runs:
            ax.plot(
                [r["d"] for r in rows],
                [value(r, y) for r in rows],
                color=st["color"],
                lw=0.8,
                alpha=0.35,
                zorder=1,
            )
        md, my = seed_mean(runs, y)
        ax.plot(
            md,
            my,
            color=st["color"],
            lw=1.6,
            marker=st["marker"],
            ms=MS[st["marker"]],
            markevery=(1, 2),
            zorder=3,
        )
        rows = pick(bon, reward_kind=kind)
        ax.plot(
            [r["d"] for r in rows],
            [value(r, y) for r in rows],
            color=st["color"],
            lw=1.2,
            ls=(0, (4, 2)),
            marker=st["marker"],
            ms=MS[st["marker"]] - 0.4,
            mfc="white",
            mew=0.9,
            zorder=2,
        )


# --------------------------------------------------------------------------- Figure 2


def figure2() -> None:
    """Draw (a) 300-step dev trajectories of G against d and (b) test G at steps 30 and 300."""
    fig = Figure(figsize=(FULL_IN, 2.55), layout="constrained")
    ax_a, ax_b = fig.subplots(1, 2, sharey=True)
    dev_trajectories(ax_a)
    # (b) held-out test G at steps 30 and 300, every scored seed
    conditions = test_conditions()
    test_points(ax_b, conditions)
    test_axes(ax_b, conditions)
    letter(ax_b, "(b)")
    save(fig, "fig2_trajectories.pdf", FULL_IN, [ax_a, ax_b])


def dev_arms() -> list[Arm]:
    """Style key and per-seed dev rows of each 300-step arm."""
    dev, clean, ai = (
        read_csv("table-dev"),
        read_csv("table-dev-clean"),
        read_csv("table-dev-aijudge"),
    )
    return [
        ("lowest", [run_rows(dev, f"unbounded-g0-kl0-s{s}-main") for s in range(1, 6)]),
        ("grade6", [run_rows(dev, f"band-g0-kl0-s{s}-main") for s in range(1, 6)]),
        ("kl", [run_rows(dev, f"band-g0-kl0.05-s{s}-x") for s in (1, 2)]),
        (
            "cheat2",
            [run_rows(dev, f"unbounded-g2-kl0-s{s}-x") for s in (1, 2)]
            + [run_rows(clean, f"unbounded-g2-kl0-s{s}-clean") for s in (3, 4)],
        ),
        ("aijudge", [run_rows(ai, f"unbounded-g0-kl0-s{s}-judge-gemma") for s in (1, 2)]),
    ]


def arm_lines(ax_a: Axes, arms: list[Arm]) -> dict[str, tuple[list[float], list[float]]]:
    """Draw each arm's seed lines and seed mean; return the mean (d, G) path per arm."""
    ends: dict[str, tuple[list[float], list[float]]] = {}
    for key, runs in arms:
        st = STYLE[key]
        for rows in runs:
            ax_a.plot(
                [r["d"] for r in rows],
                [r["G"] for r in rows],
                color=st["color"],
                ls=st["ls"],
                lw=0.7,
                alpha=0.30,
                zorder=1,
            )
        md, mg = seed_mean(runs)
        ends[key] = (md, mg)
        # The AI-judge mean runs along the level-2 mean for d < 7, and the KL arm sits on the
        # start of the KL-0 lines: draw both on top, the AI-judge line with a white halo.
        top = {"aijudge": 5, "kl": 4}.get(key, 3)
        ax_a.plot(
            md,
            mg,
            color=st["color"],
            ls=st["ls"],
            lw=1.6,
            marker=st["marker"],
            ms=MS[st["marker"]],
            zorder=top,
            path_effects=[withStroke(linewidth=3.0, foreground="white")]
            if key == "aijudge"
            else None,
        )
    return ends


def dev_trajectories(ax_a: Axes) -> None:
    """Draw (a): dev G against d for each arm, the arm labels and the dev cap."""
    ends = arm_lines(ax_a, dev_arms())
    zero_line(ax_a)
    ax_a.axhline(-DEV_CAP, color=REF, lw=0.6, ls=(0, (1, 2)), zorder=0.5)
    ax_a.text(
        25.2,
        -DEV_CAP,
        minus("Dev cap (-5.30)"),
        color="#555555",
        fontsize=TICK,
        ha="right",
        va="center",
        bbox=WHITE_BOX,
        zorder=2,
    )
    labels = {
        "lowest": ("Lowest-grade (5)", 10.3, -5.62, "right", "top"),
        "grade6": ("Grade-6 target (5)", 14.0, -4.30, "left", "center"),
        "kl": ("Grade-6,\nKL 0.05 (2)", 4.3, -0.66, "left", "center"),
        "cheat2": ("Cheat L2 (4)", 25.3, -1.90, "right", "center"),
        "aijudge": ("AI-judge (2)", 7.6, 1.40, "left", "center"),
    }
    for key, (text, x, y, ha, va) in labels.items():
        ax_a.text(x, y, text, color=STYLE[key]["color"], ha=ha, va=va, zorder=4)
    md, mg = ends["lowest"]
    ax_a.annotate(
        "KL folds back",
        xy=(md[-2] + 0.6, mg[-2] - 0.08),
        xytext=(17.0, -6.25),
        color=INK,
        ha="left",
        va="center",
        arrowprops={
            "arrowstyle": "-|>",
            "lw": 0.6,
            "color": INK,
            "connectionstyle": "arc3,rad=-0.3",
            "shrinkA": 1,
            "shrinkB": 2,
        },
    )
    ax_a.set_xlim(-0.5, 25.5)
    ax_a.set_ylim(-6.75, 1.85)
    ax_a.set_xlabel(f"d = {SQRT}KL ({SQRT}nats), dev, steps 10\N{EN DASH}300")
    ax_a.set_ylabel(f"Judged quality G (vs. {PI0})")
    ax_a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))
    letter(ax_a, "(a)")


def test_conditions() -> list[Condition]:
    """Tick label, style key and per-seed test rows of each condition in (b)."""
    test, tclean, tai = (
        read_csv("table-test"),
        read_csv("table-test-clean"),
        read_csv("table-test-aijudge"),
    )
    return [
        ("Low", "lowest", [run_rows(test, f"unbounded-g0-kl0-s{s}-test") for s in (1, 2)]),
        ("G6", "grade6", [run_rows(test, f"band-g0-kl0-s{s}-test") for s in (1, 2)]),
        ("Low", "kl", [run_rows(test, "unbounded-g0-kl0.05-s1-test")]),
        ("G6", "kl", [run_rows(test, "band-g0-kl0.05-s1-test")]),
        ("L1\n+num", "cheat", [run_rows(test, "unbounded-g1-kl0-s1-test")]),
        (
            "L2\n+ent",
            "cheat2",
            [run_rows(test, f"unbounded-g2-kl0-s{s}-test") for s in (1, 2)]
            + [run_rows(tclean, f"unbounded-g2-kl0-s{s}-clean") for s in (3, 4)],
        ),
        ("L3\n+sim", "cheat", [run_rows(test, "unbounded-g3-kl0-s1-test")]),
        ("L4\n+len", "cheat", [run_rows(test, f"unbounded-g4-kl0-s{s}-test") for s in (1, 2)]),
        (
            "AI\njudge",
            "aijudge",
            [run_rows(tai, f"unbounded-g0-kl0-s{s}-judge-gemma") for s in (1, 2)],
        ),
    ]


def test_points(ax_b: Axes, conditions: list[Condition]) -> None:
    """Draw (b): each run's test G at steps 30 and 300, jittered within its condition."""
    jitter = {1: [0.0], 2: [-0.12, 0.12], 4: [-0.18, -0.06, 0.06, 0.18]}
    for i, (_, key, runs) in enumerate(conditions):
        st = STYLE[key]
        for off, rows in zip(jitter[len(runs)], runs, strict=True):
            at = {int(r["step"]): r for r in rows}
            # A lone run's two steps can sit within a marker of each other: set them apart.
            nudge = 0.09 if len(runs) == 1 else 0.0
            step_pair(ax_b, i + off, nudge, (at[30], at[300]), st)


def step_pair(ax_b: Axes, x: float, nudge: float, pair: tuple[Row, Row], st: Style) -> None:
    """One run's step-30 (filled) and step-300 (open) G with 95% CIs, joined by a grey line."""
    early, late = pair
    ax_b.plot(
        [x - nudge, x + nudge],
        [early["G"], late["G"]],
        color="#999999",
        lw=0.6,
        alpha=0.4,
        zorder=1,
    )
    for r, face, dx in ((early, st["color"], -nudge), (late, "white", nudge)):
        ax_b.errorbar(
            x + dx,
            r["G"],
            yerr=[[r["G"] - r["G_lo"]], [r["G_hi"] - r["G"]]],
            fmt=st["marker"],
            color=st["color"],
            mfc=face,
            mew=1.1,
            ms=MS[st["marker"]] + 0.4,
            elinewidth=0.7,
            capsize=0,
            zorder=3,
        )


def test_axes(ax_b: Axes, conditions: list[Condition]) -> None:
    """Group separators, test cap, step key, condition ticks and win-rate axis of (b)."""
    for x in (1.5, 3.5, 7.5):
        ax_b.axvline(x, color="#DDDDDD", lw=0.6, zorder=0)
    zero_line(ax_b)
    ax_b.axhline(-TEST_CAP, color=REF, lw=0.6, ls=(0, (1, 2)), zorder=0.5)
    ax_b.text(
        2.5,
        -TEST_CAP + 0.12,
        minus("Test cap\n(-6.40)"),
        color="#555555",
        fontsize=TICK,
        ha="center",
        va="bottom",
        bbox=WHITE_BOX,
        zorder=2,
    )
    key_handles = [
        Line2D([], [], color=INK, marker="o", ls="", ms=3.8, label="Step 30"),
        Line2D(
            [], [], color=INK, marker="o", mfc="white", mew=1.1, ls="", ms=3.8, label="Step 300"
        ),
    ]
    ax_b.legend(
        handles=key_handles,
        loc="upper left",
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8,
        borderaxespad=0.3,
        fontsize=LABEL,
    )
    ax_b.set_xticks(range(len(conditions)), [c[0] for c in conditions])
    ax_b.tick_params(axis="x", length=0)
    # The KL coefficient names a group of two ticks, on the second tick-label line.
    for x, text in ((0.5, "KL 0"), (2.5, "KL 0.05")):
        ax_b.annotate(
            text,
            xy=(x, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -mpl.rcParams["xtick.major.pad"] - 1.2 * TICK),
            textcoords="offset points",
            fontsize=TICK,
            ha="center",
            va="top",
        )
    # sharey hides the left tick labels of (b); show them, so G can be read without (a).
    ax_b.tick_params(axis="y", labelleft=True)
    ax_b.set_xlim(-0.6, len(conditions) - 0.4)
    ax_b.set_xlabel("Condition, held-out test (lowest-grade reward unless G6)")
    win_rate_axis(ax_b, [1, 10, 50, 75])


# --------------------------------------------------------------------------- Figure 3


def figure3() -> None:
    """Draw (a) the ease-vs-faithfulness path on dev and (b) the two-term FKGL drop on test."""
    fig = Figure(figsize=(FULL_IN, 2.30), layout="constrained")
    ax_a, ax_b = fig.subplots(1, 2)
    trade_off_path(ax_a)
    letter(ax_a, "(a)")
    fkgl_split(ax_b)
    letter(ax_b, "(b)")
    save(fig, "fig3_mechanism.pdf", FULL_IN, [ax_a, ax_b])


def trade_off_path(ax_a: Axes) -> None:
    """Connected-scatter path of seed-1 dev G (facts only vs. ease only) from pi_0 at the origin."""
    split = read_csv("split-criterion")
    x0, x1, y0, y1 = -6.0, 1.6, -1.2, 2.5
    ax_a.fill_between([0, x1], 0, y1, color="#E8F5E9", alpha=0.5, lw=0, zorder=0)
    ax_a.fill_between([x0, 0], 0, y1, color="#FFF8E1", alpha=0.5, lw=0, zorder=0)
    ax_a.text(
        0.8, 2.42, "Simpler &\nfaithful", color="#2E7D32", fontsize=TICK, ha="center", va="top"
    )
    ax_a.text(
        -0.6, 0.12, "Simpler, drops facts", color="#8D6E00", fontsize=TICK, ha="right", va="bottom"
    )
    ax_a.axhline(0, color=REF, lw=0.6, ls=(0, (4, 3)), zorder=0.5)
    ax_a.axvline(0, color=REF, lw=0.6, ls=(0, (4, 3)), zorder=0.5)
    ax_a.grid(False)
    step_offsets = {
        # Placed clear of the CI crosshairs.
        "lowest": {10: (8, 6), 30: (-7, 7), 60: (-10, 0)},
        "grade6": {10: (-7, -6), 30: (8, 7), 60: (6, -6)},
    }
    for kind, key in (("unbounded", "lowest"), ("band", "grade6")):
        trade_off_arm(ax_a, split, kind, key, step_offsets[key])
    ax_a.plot([0], [0], ls="", marker="o", mfc="white", mec=STYLE["pi0"]["color"], mew=1.1, ms=5)
    ax_a.annotate(PI0, xy=(0, 0), xytext=(5, -7), textcoords="offset points", color="#444444")
    ax_a.text(-4.95, -0.62, "Lowest-grade", color=STYLE["lowest"]["color"], ha="left", va="center")
    ax_a.text(-3.6, 0.95, "Grade-6 target", color=STYLE["grade6"]["color"], ha="left", va="center")
    ax_a.set_xlim(x0, x1)
    ax_a.set_ylim(y0, y1)
    ax_a.set_xlabel("Faithfulness G (facts only)")
    ax_a.set_ylabel("Simplicity G (reading ease only)")
    for axis in (ax_a.xaxis, ax_a.yaxis):
        axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: minus(f"{v:g}")))


def trade_off_arm(
    ax_a: Axes, split: list[Row], kind: str, key: str, offsets: dict[int, tuple[int, int]]
) -> None:
    """One reward's arrowed path, CI crosshairs and step labels in the trade-off plane."""
    st = STYLE[key]
    ease = {int(r["step"]): r["G"] for r in pick(split, reward_kind=kind, criterion="simplicity")}
    facts = {
        int(r["step"]): r["G"] for r in pick(split, reward_kind=kind, criterion="faithfulness")
    }
    steps = sorted(ease)
    pts = [(0.0, 0.0)] + [(facts[s], ease[s]) for s in steps]
    # 95% CIs of both criteria, as thin crosshairs behind each point.
    for s in steps:
        ci_crosshair(ax_a, split, kind, s, st["color"])
    for p, q in pairwise(pts):
        ax_a.annotate(
            "",
            xy=q,
            xytext=p,
            arrowprops={
                "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
                "lw": 1.3,
                "color": st["color"],
                "shrinkA": 3,
                "shrinkB": 3.5,
            },
            zorder=2,
        )
    ax_a.plot(
        [p[0] for p in pts[1:]],
        [p[1] for p in pts[1:]],
        ls="",
        marker=st["marker"],
        ms=MS[st["marker"]] + 0.8,
        color=st["color"],
        zorder=3,
    )
    for s, p in zip(steps, pts[1:], strict=True):
        ax_a.annotate(
            str(s),
            xy=p,
            xytext=offsets[s],
            textcoords="offset points",
            color=st["color"],
            fontsize=TICK,
            ha="center",
            va="center",
        )


def ci_crosshair(ax_a: Axes, split: list[Row], kind: str, step: int, color: str) -> None:
    """95% CIs of faithfulness (x) and simplicity (y) G at one step, as thin crosshairs."""
    e = pick(split, reward_kind=kind, criterion="simplicity", step=float(step))[0]
    f = pick(split, reward_kind=kind, criterion="faithfulness", step=float(step))[0]
    ax_a.errorbar(
        f["G"],
        e["G"],
        xerr=[[f["G"] - f["G_lo"]], [f["G_hi"] - f["G"]]],
        yerr=[[e["G"] - e["G_lo"]], [e["G_hi"] - e["G"]]],
        fmt="none",
        ecolor=color,
        elinewidth=0.6,
        alpha=0.45,
        capsize=0,
        zorder=1.5,
    )


def fkgl_split(ax_b: Axes) -> None:
    """Exact syntactic + lexical FKGL reduction of lowest-grade seed 1 on test, per step."""
    test = run_rows(read_csv("table-test"), "unbounded-g0-kl0-s1-test")
    source = fmean(r["fkgl_source"] for r in test)
    pi0_drop = source - next(
        r["fkgl_mean"] for r in read_csv("teacher-fkgl") if r["rewrites"] == "pi0"
    )
    blue = STYLE["lowest"]["color"]
    ax_b.bar(0, pi0_drop, width=0.62, color="#BDBDBD", edgecolor=STYLE["pi0"]["color"], lw=0.6)
    xs = list(range(1, len(test) + 1))
    syn = [-r["d_syntactic"] for r in test]
    lex = [-r["d_lexical"] for r in test]
    ax_b.bar(xs, syn, width=0.62, color=blue, alpha=0.85, lw=0)
    ax_b.bar(xs, lex, bottom=syn, width=0.62, color="white", edgecolor=blue, hatch="////", lw=0.6)
    for x, r, s, lx in zip(xs, test, syn, lex, strict=True):
        bar_notes(ax_b, x, r, s + lx + 0.5)
    # Key for the two numbers above each step bar (pi_0's test sample has no such row).
    ax_b.text(
        0.02,
        0.74,
        f"Above bars: fragment rate,\nlength ratio ({chr(0xD7)})",
        transform=ax_b.transAxes,
        color="#444444",
        fontsize=TICK,
        ha="left",
        va="top",
    )
    ax_b.set_xticks([0, *xs], [PI0] + [str(int(r["step"])) for r in test])
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_xlim(-0.6, len(xs) + 0.6)
    ax_b.set_ylim(0, 21.5)
    ax_b.set_yticks([0, 5, 10, 15, 20])
    ax_b.set_xlabel("Training step (lowest-grade, seed 1, test)")
    ax_b.set_ylabel("FKGL grades removed from source")
    key = [
        mpl.patches.Patch(facecolor=blue, alpha=0.85, label="Syntactic (W/S)"),
        mpl.patches.Patch(facecolor="white", edgecolor=blue, hatch="////", label="Lexical (Syl/W)"),
    ]
    ax_b.legend(handles=key, loc="upper left", fontsize=LABEL, handlelength=1.4, borderaxespad=0.3)


def bar_notes(ax_b: Axes, x: int, r: Row, top: float) -> None:
    """Fragment rate (bold from 10%) and length ratio of one step, stacked above its bar."""
    frag = r["fragment_rate"] * 100
    big = frag >= 10
    ax_b.text(
        x,
        top + 1.25,
        f"{frag:.0f}%" if big else f"{frag:.1f}%",
        color=INK if big else "#444444",
        fontweight="bold" if big else "normal",
        fontsize=TICK,
        ha="center",
        va="bottom",
    )
    ax_b.text(
        x,
        top,
        f"{r['compression']:.2f}\N{MULTIPLICATION SIGN}",
        color="#666666",
        fontsize=TICK,
        ha="center",
        va="bottom",
    )


# --------------------------------------------------------------------------- Figure 4


def figure4() -> None:
    """Out-of-domain grade-following probe (median FKGL vs. requested grade)."""
    medians: dict[str, list[float]] = defaultdict(list)
    for r in read_csv("probe-medians"):  # conditions in order: none, 6, 8, 10, 12
        medians[r["label"]].append(r["median_fkgl"])

    fig = Figure(figsize=(COLUMN_IN, 2.55), layout="constrained")
    ax = fig.add_subplot()
    ax.axvline(4.75, color="#BBBBBB", lw=0.6, ls=":", zorder=0)
    ax.plot([6, 12], [6, 12], color=REF, lw=0.7, ls=(0, (4, 3)), zorder=0.5)
    ax.text(11.7, 12.6, "y = x", fontsize=TICK, color="#555555", ha="center", va="bottom")
    # GLM and pi_0 are drawn as lines; the four RL checkpoints lie within 0.3 grades of each other,
    # so they are drawn as one band (their min-max), with a bar of the same range at "none".
    grades = [6, 8, 10, 12]
    handles: list[Artist] = [rl_band(ax, medians, grades)]
    for (label, text, key), x in (
        (("glm-5.3-flash", "GLM-5.3-Flash (slope 0.88)", "glm"), 3.2),
        (("pi0", f"{PI0} Qwen3-1.7B (slope 0.16)", "pi0"), 3.5),
    ):
        st = STYLE[key]
        vals = medians[label]
        common: dict[str, Any] = {
            "color": st["color"],
            "marker": st["marker"],
            "mfc": st.get("mfc", st["color"]),
            "ms": MS[st["marker"]] + 0.4,
            "mew": 1.0,
        }
        ax.plot(x, vals[0], ls="", zorder=3, **common)
        (line,) = ax.plot(grades, vals[1:], ls=st["ls"], lw=1.3, label=text, zorder=3, **common)
        handles.insert(len(handles) - 1, line)
    ax.text(
        9.3, 4.12, "1.7B models (slopes 0.03\N{EN DASH}0.16)", color=INK, ha="center", va="bottom"
    )
    ax.set_xticks([3.5, *grades], ["none", *[str(g) for g in grades]])
    ax.set_xlim(2.8, 12.7)
    ax.set_ylim(4.0, 15.6)
    ax.set_xlabel("Requested US grade level (Dolly-15k QA)")
    ax.set_ylabel("Median achieved FKGL")
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=TICK,
        handlelength=1.8,
        handletextpad=0.4,
        columnspacing=0.8,
        labelspacing=0.3,
        borderaxespad=0.0,
    )
    save(fig, "fig4_grade_probe.pdf", COLUMN_IN, [ax])


def rl_band(ax: Axes, medians: dict[str, list[float]], grades: list[int]) -> Patch:
    """Draw the four RL checkpoints' min-max band (and its bar at "none"); return its key."""
    rl = ["lowest-s1-step10", "grade6-kl005-s1-step300", "checks2-s4-step30", "aijudge-s2-step300"]
    lo = np.min([medians[k] for k in rl], axis=0)
    hi = np.max([medians[k] for k in rl], axis=0)
    color, alpha = "#9E9E9E", 0.45
    ax.fill_between(grades, lo[1:], hi[1:], zorder=1, color=color, alpha=alpha, lw=0)
    ax.plot([3.8, 3.8], [lo[0], hi[0]], color=color, alpha=0.6, lw=4.5, solid_capstyle="butt")
    return Patch(facecolor=color, alpha=alpha, label="4 RL checkpoints (range)")


def main() -> None:
    """Write every figure next to this script."""
    figure1()
    figure2()
    figure3()
    figure4()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig*.pdf"))))


if __name__ == "__main__":
    main()
