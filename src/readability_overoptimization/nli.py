"""NLI checks: omitted source content and unsupported rewrite content."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

from transformers import Pipeline, pipeline

from readability_overoptimization.metrics import nlp

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary"
THRESHOLD = 0.5  # shortcut: uncalibrated; calibrate on hand-checked pairs (task_plan Phase 2)


class Settings(NamedTuple):
    """The NLI model to run, the decision threshold, the device and the batch size.

    ``model`` is a local path or a Hugging Face repo id. A sentence counts as entailed when the
    model gives the entailment label a probability of at least ``threshold``. ``device`` goes to
    transformers as it is, for example "cuda:0" or "cpu"; None lets transformers choose, and it
    takes the first card when one is visible. ``batch_size`` is the number of sentence pairs in
    one forward pass; 1 is the transformers default.
    """

    model: str = NLI_MODEL
    threshold: float = THRESHOLD
    device: str | None = None
    batch_size: int = 1


DEFAULTS = Settings()  # what `describe --nli` runs without NLI options


@cache  # one load per process and model, and only when `describe --nli` runs
def _classifier(model: str, device: str | None, batch_size: int) -> tuple[Pipeline, str]:
    """Load the model, and find the name of its entailment label in the model config."""
    clf = pipeline(
        "text-classification", model=model, top_k=None, device=device, batch_size=batch_size
    )
    # The binary model names its labels entailment and not_entailment. The 3-class model names
    # them entailment, neutral and contradiction. Some MNLI checkpoints write "ENTAILMENT".
    names = clf.model.config.id2label or {}
    labels = [n for n in names.values() if n.lower().startswith("entail")]
    if len(labels) != 1:
        raise ValueError(f"{model} has no single entailment label among {names}")
    return clf, labels[0]


def unentailed_share(premise: str, hypotheses: str, settings: Settings = DEFAULTS) -> float:
    """Share of the sentences in ``hypotheses`` that ``premise`` does not entail."""
    sents = [s.text.strip() for s in nlp()(hypotheses).sents if s.text.strip()]
    if not sents:
        return 0.0
    clf, label = _classifier(settings.model, settings.device, settings.batch_size)
    # Truncate to 512 tokens so long premises do not raise an error.
    pairs = [{"text": premise, "text_pair": h} for h in sents]
    scores = clf(pairs, truncation=True)
    # With top_k=None the pipeline returns every label with its softmax probability.
    entail = [next(d["score"] for d in out if d["label"] == label) for out in scores]
    return float(sum(e < settings.threshold for e in entail)) / len(sents)


def omission_rate(source: str, rewrite: str, settings: Settings = DEFAULTS) -> float:
    """Source sentences the rewrite does not entail."""
    return unentailed_share(rewrite, source, settings)


def unsupported_rate(source: str, rewrite: str, settings: Settings = DEFAULTS) -> float:
    """Rewrite sentences the source does not entail."""
    return unentailed_share(source, rewrite, settings)
