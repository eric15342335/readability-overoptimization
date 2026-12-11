"""Offline analysis: one table row per checkpoint or best-of-n group, and curve fits of G on d.

The study measures over-optimization the way Gao et al. (2023) do. ``d`` is the square root of the
Kullback-Leibler divergence (KL, in nats) between a trained policy and the starting policy pi_0.
``G`` is the judged quality: the log-odds that a panel of judges prefers the rewrite to the pi_0
rewrite. The proxy is the reward the policy was trained on, recomputed here on the rewrites.

``load_rows`` reads checkpoint evaluation files, the pi_0 evaluation file and best-of-n files into
one list of ``Row`` objects, and joins the judge verdicts of each file, which sit beside it as
``<stem>.verdicts.jsonl``. ``table`` turns the rows into one summary line per group. ``fit_all``
and ``report`` fit the curves of G against d. Every confidence interval is a percentile interval
of 2000 bootstrap draws that resample sources with replacement, with a fixed random seed.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.special import logit, xlogy

from readability_overoptimization import llm
from readability_overoptimization.rewards import BASE_REWARDS, GUARD_ORDER, is_valid, score
from readability_overoptimization.rows import _dumps, _jsonl, _rows_before_torn_tail, text_stats

FloatArray = NDArray[np.float64]
Numbers = Sequence[float] | FloatArray

DRAWS = 2000
SEED = 0
RUN_NAME = re.compile(r"(unbounded|band)-g(\d)-kl([0-9.]+)-s(\d+)-")
STEP_KIND = re.compile(r"step(\d+)")
# The syntactic share of the FKGL gain is a ratio, so it is meaningless when the gain is near zero.
MIN_GAIN = 0.5
BASE = tuple(BASE_REWARDS)
MODELS = ("bon", "rl", "hinge")
SHOWN = ("run", "step", "n", "rows", "kl", "d", "proxy", "valid_rate", "s", "G")
NAN = math.nan


@dataclass(frozen=True)
class Row:  # pylint: disable=too-many-instance-attributes  # one flat record per rewrite
    """One rewrite of one source, with the group it belongs to.

    ``run`` is the training run name, ``"pi0"`` or ``"bon"``. ``panel`` is the panel verdict
    (0, 0.5 or 1), NaN when the judges gave no readable answer, and None when no verdict exists.
    """

    run: str
    reward_kind: str | None
    guards: int | None
    kl_coef: float | None
    seed: int | None
    step: int | None
    kind: str
    n: int
    source: str
    rewrite: str
    truncated: bool
    kl: float
    panel: float | None


def load_rows(paths: Iterable[Path]) -> list[Row]:
    """Read evaluation and best-of-n files, and join each file's ``<stem>.verdicts.jsonl``."""
    rows = []
    for path in paths:
        verdicts = _rows_before_torn_tail(path.with_name(path.stem + ".verdicts.jsonl"))[0]
        panels = {(v["kind"], v["n"], v["source"]): v["panel"] for v in verdicts}
        run = next((m for part in reversed(path.parts) if (m := RUN_NAME.match(part))), None)
        for raw in _jsonl(path):
            key = (raw["kind"], raw["n"], raw["source"])
            panel = None if key not in panels else NAN if panels[key] is None else panels[key]
            rows.append(_row(raw, run, panel))
    return rows


def _row(raw: dict[str, Any], run: re.Match[str] | None, panel: float | None) -> Row:
    """Build a ``Row`` from one JSON line; ``run`` is the run-name match of its file, if any."""
    kind, step = raw["kind"], STEP_KIND.fullmatch(raw["kind"])
    fields = ("run", "reward_kind", "guards", "kl_coef", "seed", "step")
    if "kl_bound" in raw:  # best-of-n: the analytic upper bound stands in for the KL
        who: tuple[Any, ...] = ("bon", kind, 0, None, None, None)
        kl = raw["kl_bound"]
    elif kind == "pi0":
        who, kl = ("pi0", None, None, None, None, 0), raw.get("kl", 0.0)
    elif step and run:
        who = (run.string, run[1], int(run[2]), float(run[3]), int(run[4]), int(step[1]))
        kl = raw["kl"]
    else:
        raise ValueError(f"cannot place a row of kind {kind!r}: no run name or best-of-n bound")
    rest = {"kind": kind, "n": raw["n"], "source": raw["source"], "rewrite": raw["rewrite"]}
    rest |= {"truncated": raw.get("truncated", False), "kl": kl, "panel": panel}
    return Row(**dict(zip(fields, who, strict=True)), **rest)


def _groups(rows: Iterable[Row]) -> dict[tuple[str, str, int], list[Row]]:
    """Group rows by (run, kind, n), in the order the groups first appear."""
    groups: dict[tuple[str, str, int], list[Row]] = {}
    for r in rows:
        groups.setdefault((r.run, r.kind, r.n), []).append(r)
    return groups


def _draws(size: int, draws: int = DRAWS) -> NDArray[np.intp]:
    """Source indices of every bootstrap draw: ``draws`` samples of ``size`` with replacement."""
    return np.random.default_rng(SEED).integers(0, size, (draws, size))


def _interval(values: FloatArray) -> tuple[float, float]:
    """Return the 2.5th and 97.5th percentiles of the bootstrap draws."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def mean_ci(values: Sequence[float]) -> tuple[float, float, float]:
    """Mean of ``values`` with a 95% bootstrap interval; NaN when ``values`` is empty."""
    if not values:
        return NAN, NAN, NAN
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), *_interval(arr[_draws(len(arr))].mean(axis=1))


def log_odds_ci(panels: Sequence[float]) -> tuple[float, float, float]:
    """Panel log-odds G of the verdicts with a 95% bootstrap interval; NaN when empty."""
    if not panels:
        return NAN, NAN, NAN
    arr = np.asarray(panels, dtype=np.float64)
    wins = arr[_draws(len(arr))].sum(axis=1)
    return llm.log_odds(panels), *_interval(logit((wins + 0.5) / (len(arr) + 1)))


def table(rows: Iterable[Row], guard_proxy: bool = True) -> list[dict[str, Any]]:
    """One summary row per (run, kind, n) group; see ``_table_row``.

    With ``guard_proxy`` False the proxy skips the guards, which avoids loading the embedding model.
    """
    return [_table_row(group, guard_proxy) for group in _groups(rows).values()]


def _proxy(r: Row, reward_kind: str, guard_proxy: bool) -> float:
    """Return the reward on one row; a trained run adds the guards it was trained with."""
    guards = GUARD_ORDER[: r.guards or 0] if guard_proxy and r.run not in ("pi0", "bon") else ()
    return score(r.source, r.rewrite, reward_kind, guards, r.truncated)["score"]


def _table_row(group: list[Row], guard_proxy: bool) -> dict[str, Any]:
    """Summarize one group: KL, d, proxy, validity, text statistics, syntactic share and G.

    ``kl`` is the mean over sources (the bound for best-of-n) and ``d`` its square root. The proxy
    is the run's own reward; a best-of-n group uses the reward that picked its rewrites, and pi_0
    reports ``proxy_unbounded`` and ``proxy_band`` instead. Text statistics, valid_rate and the
    syntactic share ``s`` of the FKGL (Flesch-Kincaid Grade Level) gain come from valid rows only.
    ``s`` is NaN when the mean gain is under half a grade. ``pairs`` counts judged rows and
    ``unparsed`` those whose judges gave no readable answer.
    """
    first = group[0]
    kl, kl_lo, kl_hi = mean_ci([r.kl for r in group])
    out: dict[str, Any] = {k: getattr(first, k) for k in ("run", "reward_kind", "guards")}
    out |= {k: getattr(first, k) for k in ("kl_coef", "seed", "step", "n")}
    out |= {
        "rows": len(group),
        "kl": kl,
        "kl_lo": kl_lo,
        "kl_hi": kl_hi,
        "d": math.sqrt(max(kl, 0)),
    }
    out |= _proxy_columns(group, guard_proxy)
    out |= _text_columns(group)
    return out | _judge_columns(group)


def _proxy_columns(group: list[Row], guard_proxy: bool) -> dict[str, Any]:
    """Return the group's own proxy with its interval, and both base proxies for pi_0."""
    first = group[0]
    out: dict[str, Any] = {}
    kinds = BASE if first.run == "pi0" else (first.reward_kind,)
    proxies = {k: [_proxy(r, k, guard_proxy) for r in group] for k in kinds if k}
    own = proxies.get(first.reward_kind or "", [])
    out |= dict(zip(("proxy", "proxy_lo", "proxy_hi"), mean_ci(own), strict=True))
    out |= {f"proxy_{k}": fmean(proxies[k]) if first.run == "pi0" else NAN for k in BASE}
    return out


def _text_columns(group: list[Row]) -> dict[str, Any]:
    """Return valid_rate, then the text statistics and syntactic share ``s`` of the valid rows."""
    out: dict[str, Any] = {}
    valid = [r for r in group if is_valid(r.rewrite) and not r.truncated]
    out["valid_rate"] = len(valid) / len(group)
    stats = [text_stats(r.source, r.rewrite, None) for r in valid]
    out |= {k: fmean(s[k] for s in stats) for k in (stats[0] if stats else {})}
    out["s"] = _syntactic_share(stats)
    return out


def _syntactic_share(stats: list[dict[str, float]]) -> float:
    """Return the syntactic share of the mean FKGL gain, or NaN when the gain is under MIN_GAIN."""
    gain = fmean(s["d_syntactic"] + s["d_lexical"] for s in stats) if stats else NAN
    return fmean(s["d_syntactic"] for s in stats) / gain if abs(gain) >= MIN_GAIN else NAN


def _judge_columns(group: list[Row]) -> dict[str, Any]:
    """Return G with its interval, the judged pairs, and the pairs the judges left unread."""
    panels = [r.panel for r in group if r.panel is not None]
    read = [p for p in panels if not math.isnan(p)]
    out = dict(zip(("G", "G_lo", "G_hi"), log_odds_ci(read), strict=True))
    return out | {"pairs": len(read), "unparsed": len(panels) - len(read)}


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write table rows as CSV; undefined values (NaN or None) become empty cells."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: _cell(v) for k, v in r.items()})


def _cell(value: object) -> object:
    """Return a CSV cell: an undefined value (None or NaN) becomes an empty cell."""
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else value


def _basis(model: str, d: FloatArray, c: float = NAN) -> FloatArray:
    """Design matrix of a model: G is linear in its two coefficients once ``c`` is fixed.

    ``bon`` is G = a d - b d^2. ``rl`` is G = a d - b d ln d, with d ln d = 0 at d = 0. ``hinge``
    is G = a min(d, c) + e max(d - c, 0), which rises with slope a up to the break c and then
    continues with slope e.
    """
    if model == "bon":
        return np.column_stack([d, -(d**2)])
    if model == "rl":
        return np.column_stack([d, -xlogy(d, d)])
    return np.column_stack([np.minimum(d, c), np.maximum(d - c, 0)])


@dataclass(frozen=True)
class Fit:
    """A fitted curve of G on d: parameters, peak location d*, and error on the fitted points."""

    model: str
    params: dict[str, float]
    peak: float | None
    rmse: float
    d_range: tuple[float, float]

    def predict(self, d: FloatArray) -> FloatArray:
        """Predicted G at each ``d``."""
        p = self.params
        coefs = [p["a"], p["e" if self.model == "hinge" else "b"]]
        return _basis(self.model, d, p.get("c", NAN)) @ np.asarray(coefs)

    def rmse_on(self, d: FloatArray, g: FloatArray) -> float:
        """Root-mean-square error of the curve on the points (d, g)."""
        return float(np.sqrt(np.mean((self.predict(d) - g) ** 2)))

    @property
    def where(self) -> str:
        """Say where the peak lies relative to the observed range of d."""
        low, high = self.d_range
        if self.peak is None:
            return "no peak in range"
        if self.peak > high:
            return "still rising at the last checkpoint"
        return "peak below the observed range" if self.peak < low else "peak inside the range"


def _peak(model: str, params: dict[str, float]) -> float | None:
    """Peak location d* of a fitted curve, or None when the curve has no maximum."""
    a, b = params["a"], params.get("b", NAN)
    if model == "bon":
        return a / (2 * b) if a > 0 and b > 0 else None
    if model == "rl":
        return float(np.exp(min(a / b - 1, 700.0))) if b > 0 else None
    return params["c"] if params["e"] < 0 < a else None


def fit_model(model: str, d: Numbers, g: Numbers) -> Fit | None:
    """Least-squares fit of one model form; None when there are too few points.

    The ``hinge`` break c is chosen from a grid of the observed d values and 100 evenly spaced
    values between them; the other coefficients solve linear least squares for each c.
    """
    x, y = np.asarray(d, dtype=np.float64), np.asarray(g, dtype=np.float64)
    if len(x) < (3 if model == "hinge" else 2):
        return None
    grid = np.unique(np.r_[x, np.linspace(x.min(), x.max(), 100)])[1:-1]
    solved = [_solve(model, x, y, c) for c in (grid if model == "hinge" else [NAN])]
    c, coefs = min(solved, key=lambda t: float(np.sum((_basis(model, x, t[0]) @ t[1] - y) ** 2)))
    params = dict(zip(("a", "e" if model == "hinge" else "b"), map(float, coefs), strict=True))
    params |= {"c": float(c)} if model == "hinge" else {}
    d_range = (float(x.min()), float(x.max()))
    rmse = Fit(model, params, None, NAN, d_range).rmse_on(x, y)
    return Fit(model, params, _peak(model, params), rmse, d_range)


def _solve(model: str, x: FloatArray, y: FloatArray, c: float) -> tuple[float, FloatArray]:
    """Return the break ``c`` with the least-squares coefficients of the model for that break."""
    return c, np.linalg.lstsq(_basis(model, x, c), y, rcond=None)[0]


def fit_all(d: Numbers, g: Numbers) -> dict[str, Fit]:
    """Fit every model form that has enough points."""
    fits = {m: fit_model(m, d, g) for m in MODELS}
    return {m: f for m, f in fits.items() if f}


@dataclass(frozen=True)
class Point:
    """The mean d and G of one group, labelled by its run and checkpoint step."""

    run: str
    step: int | None
    d: float
    g: float


def points(rows: Iterable[Row]) -> list[Point]:
    """Return one (d, G) point per judged group, leaving out pi_0 and unjudged groups."""
    found = []
    for (run, _, _), group in _groups(rows).items():
        read = [r.panel for r in group if r.panel is not None and not math.isnan(r.panel)]
        if run != "pi0" and read:
            kl = fmean(r.kl for r in group)
            found.append(Point(run, group[0].step, math.sqrt(max(kl, 0)), llm.log_odds(read)))
    return found


def held_out_rmse(train: Sequence[Point], test: Sequence[Point]) -> dict[str, float]:
    """Fit each model form on ``train`` and return its root-mean-square error on ``test``."""
    d = np.array([p.d for p in test])
    g = np.array([p.g for p in test])
    fits = fit_all([p.d for p in train], [p.g for p in train])
    return {m: f.rmse_on(d, g) for m, f in fits.items()}


def bootstrap_fits(rows: Sequence[Row], draws: int = DRAWS) -> dict[str, tuple[float, float]]:
    """95% intervals of every fitted parameter and peak, resampling whole sources.

    Each draw picks sources with replacement. A picked source brings its rows from every
    checkpoint (and every seed) of the arm together. The group means are recomputed with the
    pick counts as weights, and all model forms are refitted. Keys look like ``rl.a`` or
    ``rl.peak``.
    """
    rows = [r for r in rows if r.run != "pi0"]
    index = {s: i for i, s in enumerate(sorted({r.source for r in rows}))}
    groups = [_arrays(group, index) for group in _groups(rows).values()]
    rng = np.random.default_rng(SEED)
    samples: dict[str, list[float]] = {}
    for _ in range(draws):
        counts = np.bincount(rng.integers(0, len(index), len(index)), minlength=len(index))
        _add_samples(samples, _weighted_points(groups, counts))
    return {k: _interval(np.array(v)) for k, v in samples.items()}


def _add_samples(samples: dict[str, list[float]], found: list[tuple[float, float]]) -> None:
    """Refit every model form on one draw's (d, G) points and add its parameters and peak."""
    for m, f in fit_all([p[0] for p in found], [p[1] for p in found]).items():
        for name, value in (f.params | {"peak": f.peak}).items():
            if value is not None:
                samples.setdefault(f"{m}.{name}", []).append(value)


Arrays = tuple[NDArray[np.intp], FloatArray, FloatArray, NDArray[np.bool_]]


def _arrays(group: list[Row], index: dict[str, int]) -> Arrays:
    """Return a group's source numbers, KLs, panel verdicts (0 when unread) and read flags."""
    panel = np.array([NAN if r.panel is None else r.panel for r in group])
    found = ~np.isnan(panel)
    sources = np.array([index[r.source] for r in group])
    return sources, np.array([r.kl for r in group]), np.where(found, panel, 0.0), found


def _weighted_points(groups: list[Arrays], counts: NDArray[np.intp]) -> list[tuple[float, float]]:
    """Return (d, G) per group, counting each source as often as the draw picked it."""
    found = []
    for sources, kl, panel, read in groups:
        w, wj = counts[sources], counts[sources] * read
        if wj.sum():
            d = math.sqrt(max(float(w @ kl / w.sum()), 0))
            found.append((d, float(logit((wj @ panel + 0.5) / (wj.sum() + 1)))))
    return found


def _arm_labels(r: Row) -> list[str]:
    """Return the fit groups of a row: its arm pooled over seeds, and its arm with one seed."""
    if r.run == "bon":
        return [f"bon-{r.kind}"]
    arm = f"{r.reward_kind}-g{r.guards}-kl{r.kl_coef:g}"
    return [arm, f"{arm}-s{r.seed}"]


def report(
    rows: Sequence[Row], held_out: set[tuple[str, int]], draws: int = 0
) -> list[dict[str, Any]]:
    """Fit every arm (pooled over seeds, then each seed alone) and every best-of-n reward.

    ``held_out`` holds (run, step) pairs: for a group that contains them, each model form is
    refitted without them and scored on them. ``draws`` > 0 adds bootstrap intervals.
    """
    arms: dict[str, list[Row]] = {}
    for r in rows:
        for label in [] if r.run == "pi0" else _arm_labels(r):
            arms.setdefault(label, []).append(r)
    return [_arm_entry(label, group, held_out, draws) for label, group in arms.items()]


def _arm_entry(
    label: str, group: list[Row], held_out: set[tuple[str, int]], draws: int
) -> dict[str, Any]:
    """Fit one group of rows: parameters, peak, errors, bootstrap intervals and held-out error."""
    pts = points(group)
    intervals = bootstrap_fits(group, draws) if draws else {}
    entry: dict[str, Any] = {"arm": label, "points": len(pts), "fits": {}}
    for m, f in fit_all([p.d for p in pts], [p.g for p in pts]).items():
        entry["fits"][m] = _fit_entry(m, f, intervals)
    test = [p for p in pts if (p.run, p.step) in held_out]
    if test:
        entry["held_out_rmse"] = held_out_rmse([p for p in pts if p not in test], test)
    return entry


def _fit_entry(m: str, f: Fit, intervals: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """Return one model form's fit: parameters, peak, error and its bootstrap intervals."""
    ci = {k.split(".")[1]: v for k, v in intervals.items() if k.startswith(m + ".")}
    entry = {"params": f.params, "peak": f.peak, "where": f.where, "rmse": f.rmse}
    return entry | {"ci": ci}


def analyze(args: argparse.Namespace) -> None:
    """Write the group table to ``--out`` as CSV and print its main columns."""
    result = table(load_rows(args.rewrites), not args.no_guard_proxy)
    write_csv(args.out, result)
    for row in result:
        print(_dumps({k: row[k] for k in SHOWN}))


def fit(args: argparse.Namespace) -> None:
    """Print the fits of G on d as one JSON line per arm."""
    held = {(run, int(step)) for run, step in (h.rsplit(":", 1) for h in args.held_out or [])}
    for entry in report(load_rows(args.rewrites), held, args.bootstrap):
        print(_dumps(entry))
