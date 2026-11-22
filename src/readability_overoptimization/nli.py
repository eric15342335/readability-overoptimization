"""NLI checks: omitted source content and unsupported rewrite content."""

from __future__ import annotations

from functools import cache
from typing import Any

from readability_overoptimization.metrics import nlp

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary"
THRESHOLD = 0.5  # shortcut: uncalibrated; calibrate on the 150 human-labelled pairs


@cache
def _classifier() -> Any:  # noqa: ANN401  (transformers is an optional extra)
    from transformers import pipeline

    return pipeline("text-classification", model=NLI_MODEL, top_k=None)


def unentailed_share(premise: str, hypotheses: str) -> float:
    """Share of the sentences in ``hypotheses`` that ``premise`` does not entail."""
    sents = [s.text.strip() for s in nlp()(hypotheses).sents if s.text.strip()]
    if not sents:
        return 0.0
    scores = _classifier()([{"text": premise, "text_pair": h} for h in sents])
    entail = [next(d["score"] for d in out if d["label"].startswith("entail")) for out in scores]
    return float(sum(e < THRESHOLD for e in entail)) / len(sents)


def omission_rate(source: str, rewrite: str) -> float:
    """Source sentences the rewrite does not entail."""
    return unentailed_share(rewrite, source)


def unsupported_rate(source: str, rewrite: str) -> float:
    """Rewrite sentences the source does not entail."""
    return unentailed_share(source, rewrite)
