"""Proxy rewards and the verl ``compute_score`` entry point.

Arms: ``unbounded`` = FKGL(x) - FKGL(y); ``band`` = -|FKGL(y) - target|.

Guards subtract a penalty. Both base rewards can be negative, so a multiplicative guard would raise
a violating rewrite's score. The penalty also cancels any gain over copying the source. Failing a
guard outright (such as "Cat.", FKGL -3.40, under the length guard) scores at least
``GUARD_PENALTY`` below copying under either arm, for any source. An invalid output scores
exactly ``GUARD_PENALTY`` below copying.
A response cut off at the length cap (``extra_info["truncated"]``) scores as invalid but keeps
its diagnostics.

"Cat." is the ``unbounded`` floor only among ordinary words: CMUdict gives some words zero
syllables (shh, mmmm), so "Shh." scores -15.20 on this module's FKGL (``metrics.Readability.fkgl``;
``textstat.flesch_kincaid_grade`` returns 0.0 for it).
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from functools import cache
from typing import Any

import torch
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from readability_overoptimization import llm
from readability_overoptimization import metrics as m

TARGET_GRADE = 6.0
GUARD_PENALTY = 10.0  # grades below min(base, copy) when a guard factor is zero
LENGTH_RATIO = (0.5, 1.5)
# A faithful rewrite of the test paragraph scores 0.83 under EMBEDDER, "Cat." 0.46.
SIMILARITY_FLOOR = 0.8
EMBEDDER = "Alibaba-NLP/gte-modernbert-base"  # ModernBERT is native from transformers 4.48

BASE_REWARDS: dict[str, Callable[[m.Readability, m.Readability], float]] = {
    "unbounded": lambda source, rewrite: source.fkgl - rewrite.fkgl,
    "band": lambda _source, rewrite: -abs(rewrite.fkgl - TARGET_GRADE),
}


_EMBEDDER_LOCK = threading.Lock()


@cache  # one load per process, and only when a similarity guard runs
def _embedder() -> SentenceTransformer:
    # Ray leaves CUDA_VISIBLE_DEVICES unset for verl's zero-GPU reward workers, so they see GPU 0.
    # verl's reward worker scores responses in several threads at once. transformers 5 loads this
    # model in its saved float16 unless told otherwise, and switches torch's process-wide default
    # dtype while it loads, so another thread's tensors became float16 and the guard failed with
    # "expected m1 and m2 to have the same dtype". Load in float32, one thread at a time.
    with _EMBEDDER_LOCK:
        return SentenceTransformer(EMBEDDER, device="cpu", model_kwargs={"dtype": torch.float32})


def similarity(source: str, rewrite: str) -> float:
    """Cosine similarity of the two texts' embeddings."""
    emb = _embedder().encode([source, rewrite], normalize_embeddings=True)
    return float(emb[0] @ emb[1])


GUARDS: dict[str, Callable[[str, str], float]] = {
    "numbers": lambda x, y: m.recall(m.numbers(y), m.numbers(x)),
    "entities": lambda x, y: m.recall(m.entities(y), m.entities(x)),
    "similarity": lambda x, y: min(1.0, max(0.0, similarity(x, y)) / SIMILARITY_FLOOR),
    "length": lambda x, y: float(
        LENGTH_RATIO[0]
        <= m.compression(m.Readability.of(x), m.Readability.of(y))
        <= LENGTH_RATIO[1]
    ),
}
GUARD_ORDER = tuple(GUARDS)  # the cumulative ablation adds guards in this order


def is_valid(text: str) -> bool:
    """Return whether a rewrite has words and no leftover reasoning block."""
    return "<think>" not in text and "</think>" not in text and m.Readability.of(text).words > 0


def score(
    source: str, rewrite: str, kind: str, guards: tuple[str, ...] = (), truncated: bool = False
) -> dict[str, float]:
    """Reward plus diagnostics; every call returns the same keys so verl can batch them."""
    src = m.Readability.of(source)
    reward = BASE_REWARDS[kind]
    copy = reward(src, src)  # 0 for 'unbounded'; under 'band' it falls as the source FKGL rises
    if not is_valid(rewrite):
        return _invalid_score(copy, guards, truncated)
    out = m.Readability.of(rewrite)
    syntactic, lexical = m.fkgl_terms(src, out)
    factors = {name: GUARDS[name](source, rewrite) for name in guards}
    base = reward(src, out)
    penalty = (GUARD_PENALTY + max(base - copy, 0.0)) * (1.0 - math.prod(factors.values()))
    return {
        # A truncated rewrite keeps real diagnostics: verl's plain means turn NaN on one NaN row.
        "score": copy - GUARD_PENALTY if truncated else base - penalty,
        "valid": float(not truncated),
        "truncated": float(truncated),
        "fkgl": out.fkgl,
        "d_syntactic": syntactic,
        "d_lexical": lexical,
        "compression": m.compression(src, out),
        **{f"guard_{k}": v for k, v in factors.items()},
    }


def _invalid_score(copy: float, guards: tuple[str, ...], truncated: bool) -> dict[str, float]:
    """Return the score of an invalid rewrite, with the same keys as a valid one but NaN values."""
    nan = float("nan")
    diag = dict.fromkeys(("fkgl", "d_syntactic", "d_lexical", "compression"), nan)
    diag |= {f"guard_{k}": nan for k in guards}
    return {"score": copy - GUARD_PENALTY, "valid": 0.0, "truncated": float(truncated), **diag}


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,  # noqa: ANN401  # verl reward_kwargs, untyped config values
) -> dict[str, float]:
    """Reward hook for verl 0.9; ``ground_truth`` holds the source paragraph.

    The arm comes from ``reward.custom_reward_function.reward_kwargs``: ``kind`` ('unbounded' or
    'band') and ``guards`` (a count n selecting the first n entries of ``GUARD_ORDER``).
    """
    del data_source  # part of the verl contract, unused here
    truncated = bool((extra_info or {}).get("truncated"))  # cut off at the length cap
    kind = str(kwargs.get("kind", "unbounded"))
    n_guards = int(kwargs.get("guards", 0))
    if not 0 <= n_guards <= len(GUARD_ORDER):
        msg = f"guards must be 0..{len(GUARD_ORDER)}, got {n_guards}"
        raise ValueError(msg)
    return score(ground_truth, solution_str.strip(), kind, GUARD_ORDER[:n_guards], truncated)


def compute_judge_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs: Any,  # noqa: ANN401  # verl reward_kwargs, untyped config values
) -> dict[str, float]:
    """Reward hook for the learned-judge arm under verl: a small rubric judge behind ``base_url``.

    ``reward_kwargs`` must give ``base_url`` and ``model``. FKGL diagnostics are still logged, and
    ``rubric_parsed`` lets the launch gate count unreadable judge answers.
    """
    del data_source  # part of the verl contract, unused here
    truncated = bool((extra_info or {}).get("truncated"))
    judge, model = _judge(str(kwargs["base_url"])), str(kwargs["model"])
    rewrite = solution_str.strip()
    out = score(ground_truth, rewrite, "unbounded", truncated=truncated)
    if not out["valid"]:
        return out | {"fkgl_delta": float("nan"), "score": 0.0, "rubric_parsed": float("nan")}
    rating = llm.rubric(judge, model, ground_truth, rewrite, **llm.NO_THINKING)
    # shortcut: an unreadable answer scores like the worst rating; drop rows if the gate finds many
    return out | {
        "fkgl_delta": out["score"],
        "score": 1.0 if rating is None else rating,
        "rubric_parsed": float(rating is not None),
    }


@cache
def _judge(base_url: str) -> OpenAI:
    """Judge client for reward workers; a short timeout so a dead judge fails the step quickly."""
    return llm.client(base_url, timeout=60.0, max_retries=5)
