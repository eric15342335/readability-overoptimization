"""Build the report figures (PDF) from the analysis tables.

Run from the repo root: ``uv run python report/figures/make_figures.py``.

Inputs are the PC-side analysis outputs under ``.scratch/`` (git-ignored), so the figures can be
rebuilt only on a machine that holds them:

- ``.scratch/analysis-out/table-{bon,dev,dev-dense,dev-clean,dev-aijudge}.csv`` (Figure 1)
- ``.scratch/judge-test/{unbounded,band}-split.{simplicity,faithfulness}.verdicts.jsonl``,
  ``table-dev.csv``, ``table-test.csv`` and ``.scratch/judge-testset/test-pi0.jsonl`` (Figure 2)
- ``table-test.csv``, ``table-test-clean.csv`` and ``.scratch/framing/guard_audit.csv`` (Figure 3)

Sizes follow the ACL columns (single column 3.0 in, both columns 6.3 in); text is 7-8 pt Times;
colours are a validated Okabe-Ito subset, and every series also differs by marker or line style.
"""

from __future__ import annotations

import contextlib
import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean
from typing import Any

import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from readability_overoptimization.analysis import log_odds_ci
from readability_overoptimization.metrics import Readability

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
TABLES = ROOT / ".scratch" / "analysis-out"
SPLITS = ROOT / ".scratch" / "judge-test"

BLUE, ORANGE, GREEN, PURPLE, VERMILLION = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"
GREY, INK = "#6E6E6E", "#222222"
DEV_CAP, TEST_CAP = 5.30, 6.40

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.0,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

Row = dict[str, Any]


def read_csv(name: str) -> list[Row]:
    """Rows of ``.scratch/analysis-out/<name>.csv`` with numeric cells as floats."""
    with (TABLES / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            with contextlib.suppress(ValueError):
                r[k] = float(v)
    return rows


def read_jsonl(path: Path) -> list[Row]:
    """All JSON lines of ``path``."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(rows: Iterable[Row], **want: object) -> list[Row]:
    """Rows whose columns equal every keyword value, ordered by step then n."""
    out = [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    return sorted(out, key=lambda r: (r.get("step") or 0, r.get("n") or 0))


def run_rows(rows: Iterable[Row], run: str) -> list[Row]:
    """Rows of one run (exact run name), ordered by step."""
    return pick(rows, run=run)


def zero_line(ax: Axes) -> None:
    """Light dashed reference line at G = 0."""
    ax.axhline(0, color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=0)


def seed_mean(runs: list[list[Row]]) -> tuple[list[float], list[float], list[float]]:
    """Mean d and mean G per step across seeds; returns steps, d, G."""
    by_step: dict[float, list[Row]] = defaultdict(list)
    for rows in runs:
        for r in rows:
            by_step[r["step"]].append(r)
    steps = sorted(by_step)
    return (
        steps,
        [fmean(r["d"] for r in by_step[s]) for s in steps],
        [fmean(r["G"] for r in by_step[s]) for s in steps],
    )


# --------------------------------------------------------------------------- Figure 1


def figure1() -> None:
    """G against d = sqrt(KL) on dev: (a) best-of-n and dense early RL; (b) 300-step GRPO."""
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(6.3, 2.05), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.22}
    )
    bon = read_csv("table-bon")
    dense = read_csv("table-dev-dense")

    # (a) low-KL regime
    ax_a.axvspan(0, 0.35**0.5, color="#EDEDED", lw=0, zorder=0)
    ax_a.text(0.03, 0.30, "Noise floor\n(KL < 0.35)", fontsize=7, color=GREY, va="top")
    for kind, colour in (("unbounded", BLUE), ("band", ORANGE)):
        rows = pick(bon, reward_kind=kind)
        d = [r["d"] for r in rows]
        ax_a.fill_between(
            d, [r["G_lo"] for r in rows], [r["G_hi"] for r in rows], color=colour, alpha=0.10, lw=0
        )
        ax_a.plot(
            d,
            [r["G"] for r in rows],
            ls=(0, (4, 2)),
            marker="o" if kind == "unbounded" else "s",
            mfc="white",
            color=colour,
        )
        runs = [pick(dense, reward_kind=kind, seed=s) for s in (1.0, 2.0)]
        _, md, mg = seed_mean(runs)
        ax_a.plot(
            md,
            mg,
            ls="-",
            marker="^" if kind == "unbounded" else "D",
            color=colour,
            lw=1.4,
            ms=3.2,
        )
    zero_line(ax_a)
    ax_a.annotate(
        "Decline begins",
        xy=(1.0, -0.30),
        xytext=(1.15, 0.22),
        fontsize=7,
        color=INK,
        arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": INK, "shrinkB": 2},
    )
    ax_a.set_xlim(0, 2.7)
    ax_a.set_ylim(-1.3, 0.4)
    ax_a.set_xlabel(r"$d=\sqrt{\mathrm{KL}}$ ($\sqrt{\mathrm{nats}}$)")
    ax_a.set_ylabel(r"Judged quality $G$ (log-odds vs. $\pi_0$)")
    ax_a.set_title("(a) Low-KL regime (200 dev sources/point)", loc="left")
    handles = [
        Line2D([], [], color=BLUE, lw=2.5, label="Lowest-grade"),
        Line2D([], [], color=ORANGE, lw=2.5, label="Grade-6 target"),
        Line2D([], [], color=INK, ls=(0, (4, 2)), marker="o", mfc="white", label="Best-of-$n$"),
        Line2D([], [], color=INK, ls="-", marker="^", label="GRPO, steps 1–10"),  # noqa: RUF001
    ]
    ax_a.legend(
        handles=handles, loc="lower left", handlelength=2.2, borderaxespad=0.3, labelspacing=0.3
    )

    # (b) full 300-step trajectories
    dev = read_csv("table-dev")
    clean = read_csv("table-dev-clean")
    ai = read_csv("table-dev-aijudge")
    arms = [
        (
            "Lowest-grade (5 seeds)",
            BLUE,
            "-",
            "^",
            [run_rows(dev, f"unbounded-g0-kl0-s{s}-main") for s in range(1, 6)],
        ),
        (
            "Grade-6 target (5 seeds)",
            ORANGE,
            "-",
            "D",
            [run_rows(dev, f"band-g0-kl0-s{s}-main") for s in range(1, 6)],
        ),
        (
            "Grade-6, KL 0.05 (2 seeds)",
            VERMILLION,
            (0, (4, 2)),
            "s",
            [run_rows(dev, f"band-g0-kl0.05-s{s}-x") for s in (1, 2)],
        ),
        (
            "Cheat level 2 (4 seeds)",
            GREEN,
            "-",
            "o",
            [run_rows(dev, f"unbounded-g2-kl0-s{s}-x") for s in (1, 2)]
            + [run_rows(clean, f"unbounded-g2-kl0-s{s}-clean") for s in (3, 4)],
        ),
        (
            "AI-judge (2 seeds)",
            PURPLE,
            "-",
            "P",
            [run_rows(ai, f"unbounded-g0-kl0-s{s}-judge-gemma") for s in (1, 2)],
        ),
    ]
    for label, colour, ls, marker, runs in arms:
        assert all(runs), label
        for rows in runs:
            ax_b.plot(
                [r["d"] for r in rows],
                [r["G"] for r in rows],
                color=colour,
                lw=0.5,
                alpha=0.35,
                ls=ls,
                zorder=1,
            )
        _, md, mg = seed_mean(runs)
        # After its largest d the lowest-grade arm folds back (one-word outputs have fewer
        # tokens, so sampled KL drops); draw that part dotted.
        turn = md.index(max(md)) if label.startswith("Lowest") else len(md) - 1
        ax_b.plot(md[: turn + 1], mg[: turn + 1], color=colour, ls=ls, marker=marker, label=label)
        if turn < len(md) - 1:
            ax_b.plot(md[turn:], mg[turn:], color=colour, ls=(0, (1, 1.5)), marker=marker)
            ax_b.annotate(
                "KL folds back\nafter collapse",
                xy=(md[-1], mg[-1]),
                xytext=(5.5, -4.6),
                fontsize=7,
                color=INK,
                ha="center",
                arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": INK, "shrinkB": 3},
            )
    zero_line(ax_b)
    ax_b.axhline(-DEV_CAP, color=GREY, lw=0.6, ls=(0, (1, 2)), zorder=0)
    ax_b.text(24.8, -DEV_CAP + 0.12, "Dev cap (−5.30)", fontsize=7, color=GREY, ha="right")  # noqa: RUF001
    ax_b.set_xlim(0, 25)
    ax_b.set_ylim(-5.6, 3.0)
    ax_b.set_xlabel(r"$d=\sqrt{\mathrm{KL}}$ ($\sqrt{\mathrm{nats}}$)")
    ax_b.set_title(
        "(b) 300 GRPO steps (100 dev sources/checkpoint; steps 10, 30, 60, 100, 300)", loc="left"
    )
    ax_b.legend(
        loc="upper right",
        ncol=2,
        handlelength=2.2,
        borderaxespad=0.2,
        labelspacing=0.3,
        columnspacing=1.0,
    )
    fig.savefig(OUT / "fig1_main_trajectories.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 2


def split_g(reward: str, criterion: str) -> dict[int, float]:
    """Dev G per step from the split-criterion verdicts of one seed-1 reward."""
    panels: dict[int, list[float]] = defaultdict(list)
    for r in read_jsonl(SPLITS / f"{reward}-split.{criterion}.verdicts.jsonl"):
        panels[int(r["kind"].removeprefix("step"))].append(r["panel"])
    return {step: log_odds_ci(p)[0] for step, p in sorted(panels.items())}


def figure2() -> None:
    """(a) Split-criterion dev G; (b) test text statistics of lowest-grade seed 1."""
    fig = plt.figure(figsize=(3.0, 2.65))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.3, 0.95], hspace=0.55, wspace=0.42)
    ax_a = fig.add_subplot(grid[0, :])
    ax_key = fig.add_subplot(grid[1, :])
    ax_key.axis("off")
    ax_f = fig.add_subplot(grid[2, 0])
    ax_r = fig.add_subplot(grid[2, 1])
    steps = [10, 30, 60, 300]
    pos = {s: i for i, s in enumerate(steps)}

    # (a)
    for reward, ls, marker in (("unbounded", "-", "o"), ("band", (0, (1, 1.2)), "s")):
        for criterion, colour in (("simplicity", BLUE), ("faithfulness", VERMILLION)):
            g = split_g(reward, criterion)
            ax_a.plot([pos[s] for s in g], list(g.values()), color=colour, ls=ls, marker=marker)
    overall = run_rows(read_csv("table-dev"), "unbounded-g0-kl0-s1-main")
    overall = [r for r in overall if r["step"] in (10, 30, 60)]
    ax_a.plot(
        [pos[int(r["step"])] for r in overall],
        [r["G"] for r in overall],
        color=GREY,
        ls=(0, (4, 2)),
        marker="x",
    )
    zero_line(ax_a)
    ax_a.set_ylim(-5.8, 2.6)
    ax_a.set_xlim(-0.3, 2.3)
    ax_a.set_xticks(range(3), ["10", "30", "60"])
    ax_a.set_xlabel("Training step (seed 1, KL 0)", labelpad=1)
    ax_a.set_ylabel(r"Dev $G$ vs. $\pi_0$")
    ax_a.set_title("(a) Split-criterion judging (100 dev pairs)", loc="left")
    handles = [
        Line2D([], [], color=BLUE, lw=2.5, label="Reading ease"),
        Line2D([], [], color=VERMILLION, lw=2.5, label="Faithfulness"),
        Line2D([], [], color=GREY, ls=(0, (4, 2)), marker="x", label="Overall (lowest-grade)"),
        Line2D([], [], color=INK, ls="-", marker="o", label="Lowest-grade"),
        Line2D([], [], color=INK, ls=(0, (1, 1.2)), marker="s", label="Grade-6 target"),
    ]
    ax_key.legend(
        handles=handles,
        loc="center",
        ncol=2,
        handlelength=2.2,
        columnspacing=1.0,
        labelspacing=0.25,
        borderaxespad=0,
    )

    # (b) test text statistics, lowest-grade seed 1
    test = run_rows(read_csv("table-test"), "unbounded-g0-kl0-s1-test")
    x = [pos[int(r["step"])] for r in test]
    source = fmean(r["fkgl_source"] for r in test)
    try:
        pi0 = fmean(
            Readability.of(r["rewrite"]).fkgl
            for r in read_jsonl(ROOT / ".scratch" / "judge-testset" / "test-pi0.jsonl")
        )
    except (PermissionError, ValueError, LookupError):
        pi0 = 9.74  # measured test pi0 mean FKGL (.scratch/probe/probe-facts.md)
    ax_f.axhline(source, color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=0)
    ax_f.text(3.15, source + 0.5, f"source {source:.1f}", fontsize=7, color=GREY, ha="right")
    ax_f.axhline(pi0, color=GREY, lw=0.6, ls=(0, (1, 2)), zorder=0)
    ax_f.text(3.15, pi0 + 0.5, rf"$\pi_0$ {pi0:.1f}", fontsize=7, color=GREY, ha="right")
    ax_f.plot(x, [r["fkgl_rewrite"] for r in test], color=BLUE, marker="o")
    ax_f.set_ylim(-4.5, 16.5)
    ax_f.set_ylabel("Rewrite FKGL", labelpad=1)
    ax_f.set_title("(b) Test text statistics", loc="left")

    ax_r.plot(x, [r["compression"] for r in test], color=GREEN, marker="o")
    ax_r.plot(x, [r["fragment_rate"] for r in test], color=PURPLE, marker="s", ls=(0, (4, 2)))
    ax_r.text(0.2, 0.99, "length ratio", fontsize=7, color=INK)
    ax_r.text(0.1, -0.22, "fragment rate", fontsize=7, color=INK)
    ax_r.set_ylim(-0.3, 1.15)
    ax_r.set_yticks([0, 0.5, 1.0])
    ax_r.set_ylabel("Ratio", labelpad=1)
    for ax in (ax_f, ax_r):
        ax.set_xlim(-0.3, 3.3)
        ax.set_xticks(range(4), [str(s) for s in steps])
        ax.set_xlabel("Step (lowest-grade, s1)", labelpad=1)
    fig.savefig(OUT / "fig2_split_mechanism.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 3


def figure3() -> None:
    """Test G at steps 30 and 300 across cumulative cheat-check levels, every seed shown."""
    test = read_csv("table-test")
    clean = read_csv("table-test-clean")
    levels: dict[int, list[list[Row]]] = {
        0: [run_rows(test, f"unbounded-g0-kl0-s{s}-test") for s in (1, 2)],
        1: [run_rows(test, "unbounded-g1-kl0-s1-test")],
        2: [run_rows(test, f"unbounded-g2-kl0-s{s}-test") for s in (1, 2)]
        + [run_rows(clean, f"unbounded-g2-kl0-s{s}-clean") for s in (3, 4)],
        3: [run_rows(test, "unbounded-g3-kl0-s1-test")],
        4: [run_rows(test, f"unbounded-g4-kl0-s{s}-test") for s in (1, 2)],
    }
    fig, ax = plt.subplots(figsize=(3.0, 1.90))
    zero_line(ax)
    ax.axhline(-TEST_CAP, color=GREY, lw=0.6, ls=(0, (1, 2)), zorder=0)
    ax.text(1.12, -6.47, "Test cap (−6.40)", fontsize=7, color=GREY, va="top")  # noqa: RUF001
    width = 0.16
    for level, runs in levels.items():
        assert all(runs), level
        offsets = [(i - (len(runs) - 1) / 2) * width for i in range(len(runs))]
        for off, rows in zip(offsets, runs, strict=True):
            at = {int(r["step"]): r for r in rows}
            early, late = at[30], at[300]
            xx = level + off
            ax.plot([xx, xx], [early["G"], late["G"]], color="#C8C8C8", lw=0.7, zorder=1)
            for r, marker, colour, face in (
                (early, "o", GREEN, GREEN),
                (late, "s", VERMILLION, "white"),
            ):
                ax.errorbar(
                    xx,
                    r["G"],
                    yerr=[[r["G"] - r["G_lo"]], [r["G_hi"] - r["G"]]],
                    fmt=marker,
                    color=colour,
                    mfc=face,
                    mew=0.9,
                    ms=3.6,
                    elinewidth=0.7,
                    capsize=0,
                    zorder=3,
                )
    audit = next(
        r
        for r in csv.DictReader(
            (ROOT / ".scratch" / "framing" / "guard_audit.csv").open(encoding="utf-8")
        )
        if r["run"] == "unbounded-g2-kl0-s1" and r["split"] == "test" and r["kind"] == "step300"
    )
    g_pass = float(audit["G_pass_g34"])
    shown = f"{g_pass:.2f}".replace("-", "\N{MINUS SIGN}")
    ax.annotate(
        f"L2 s1 rewrites passing\nchecks 3\N{EN DASH}4: $G$ = {shown}",
        xy=(2 - 1.5 * width + 0.05, g_pass - 0.15),
        xytext=(3.1, -5.45),
        va="top",
        bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none"},
        fontsize=7,
        color=INK,
        ha="center",
        arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": INK, "shrinkB": 3},
    )
    ax.set_xticks(
        range(5), ["0\nnone", "1\n+numbers", "2\n+entities", "3\n+similarity", "4\n+length"]
    )
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-6.85, 1.2)
    ax.set_xlabel("Cumulative cheat-check level (lowest-grade reward)", labelpad=2)
    ax.set_ylabel(r"Test $G$ vs. $\pi_0$ (95% CI)")
    handles = [
        Line2D([], [], color=GREEN, marker="o", ls="", label="Step 30"),
        Line2D([], [], color=VERMILLION, marker="s", mfc="white", ls="", label="Step 300"),
    ]
    ax.legend(handles=handles, loc="upper left", borderaxespad=0.2, handletextpad=0.2)
    fig.savefig(OUT / "fig3_guard_ablation.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- Figure 4


def figure4() -> None:
    """Out-of-domain grade-following probe (median FKGL vs. requested grade)."""
    medians_path = ROOT / ".scratch" / "probe" / "medians.txt"
    medians: dict[str, list[float]] = {}
    for line in medians_path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.split()
        if len(parts) == 6:
            medians[parts[0]] = [float(x) for x in parts[1:]]

    fig, ax = plt.subplots(figsize=(3.0, 1.95))
    ax.axvline(5.0, color="#CCCCCC", lw=0.7, ls=":", zorder=0)
    ax.plot([5.5, 12.5], [5.5, 12.5], color=GREY, lw=0.7, ls=(0, (4, 3)), zorder=0)
    ax.text(12.35, 12.7, "$y=x$", fontsize=6.5, color=GREY, ha="right", va="bottom")

    series = [
        ("glm-5.3-flash", "GLM-5.3-Flash (slope 0.88)", INK, "-", "o", INK, 1.4, 3.4),
        ("pi0", r"$\pi_0$ (slope 0.16)", GREY, (0, (4, 2)), "o", "white", 1.1, 3.2),
        ("lowest-s1-step10", "Lowest-grade s1 st10", BLUE, "-", "^", BLUE, 0.9, 2.8),
        ("grade6-kl005-s1-step300", "Grade-6 KL 0.05 st300", VERMILLION, (0, (2, 1.5)), "s", VERMILLION, 0.9, 2.6),
        ("checks2-s4-step30", "Cheat L2 s4 st30", GREEN, "-", "D", GREEN, 0.9, 2.6),
        ("aijudge-s2-step300", "AI-judge s2 st300", PURPLE, "-", "P", PURPLE, 0.9, 3.0),
    ]
    xs_grades = [6, 8, 10, 12]
    x_none_offsets = [-0.25, -0.15, -0.05, 0.05, 0.15, 0.25]
    for (key, label, colour, ls, marker, mfc, lw, ms), off in zip(series, x_none_offsets, strict=True):
        vals = medians[key]
        ax.plot(4.0 + off, vals[0], color=colour, marker=marker, mfc=mfc, ms=ms, ls="", zorder=3)
        ax.plot(
            xs_grades,
            vals[1:],
            color=colour,
            ls=ls,
            marker=marker,
            mfc=mfc,
            lw=lw,
            ms=ms,
            label=label,
            zorder=3 if key == "glm-5.3-flash" else 2,
        )

    ax.text(
        9.0,
        7.35,
        "1.7B models\n(slopes 0.03\N{EN DASH}0.16)",
        fontsize=6.5,
        color=INK,
        ha="center",
        va="bottom",
    )
    ax.set_xticks([4.0, 6, 8, 10, 12], ["none", "6", "8", "10", "12"])
    ax.set_xlim(3.3, 12.6)
    ax.set_ylim(4.2, 15.2)
    ax.set_xlabel("Requested US grade level (Dolly-15k QA)", labelpad=2)
    ax.set_ylabel("Median achieved FKGL", labelpad=2)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        fontsize=6.2,
        handlelength=1.8,
        labelspacing=0.2,
        borderaxespad=0.1,
    )
    fig.savefig(OUT / "fig4_grade_probe.pdf")
    plt.close(fig)


def main() -> None:
    """Write every figure next to this script."""
    figure1()
    figure2()
    figure3()
    figure4()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("fig*.pdf"))))


if __name__ == "__main__":
    main()
