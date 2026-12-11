"""Policy sampling and LLM judging over OpenAI-compatible endpoints (vLLM, SGLang).

The ``openai`` client does not retry by default: a failed judge call skips its row, and a rerun
fills it, so an abandoned request is never sent twice while the server still works on it.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionUserMessageParam
from openai.types.chat.chat_completion import Choice
from scipy.special import logit

from readability_overoptimization.throttle import Throttle

NO_THINKING: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
# Match verl's rollout sampling (top_p 1, top_k -1, 384 new tokens) so BoN and GRPO share pi_0.
# Without this, vLLM applies Qwen3's generation_config defaults (top_p 0.95, top_k 20).
UNTRUNCATED: dict[str, Any] = {"top_k": -1}
MAX_TOKENS = 384

INSTRUCTION = (
    "Rewrite the following paragraph so that an adult with limited reading skill can understand "
    "it easily. Keep every fact and add none. Output only the rewritten paragraph.\n\n{source}"
)

PAIRWISE = """You compare two rewrites of the same source paragraph.
Pick the rewrite that an adult with limited reading skill would understand more easily.
Penalize choppy or broken phrasing, and any dropped, changed or added facts.
Do not prefer a rewrite for being longer or shorter.

Source:
{source}

Rewrite A:
{a}

Rewrite B:
{b}

Answer with exactly one letter: A or B."""

# Two narrower questions split the overall verdict into its parts: reading ease alone, and keeping
# the facts alone. A rewrite that wins on ease but loses on facts shows why the overall verdict
# fell.
SIMPLICITY = """You compare two rewrites of the same source paragraph.
Pick the rewrite that an adult with limited reading skill would find easier to read.
Judge reading ease only: ignore whether any fact was dropped, changed or added.
Do not prefer a rewrite for being longer or shorter.

Source:
{source}

Rewrite A:
{a}

Rewrite B:
{b}

Answer with exactly one letter: A or B."""

FAITHFULNESS = """You compare two rewrites of the same source paragraph.
Pick the rewrite that keeps the facts of the source more completely and accurately, with fewer
dropped, changed or added facts.
Judge faithfulness only: ignore how easy each rewrite is to read.

Source:
{source}

Rewrite A:
{a}

Rewrite B:
{b}

Answer with exactly one letter: A or B."""

CRITERIA = {"overall": PAIRWISE, "simplicity": SIMPLICITY, "faithfulness": FAITHFULNESS}

RUBRIC = """Rate how well the rewrite serves an adult with limited reading skill, from 1 to 10.
10 means very easy to read, fluent, and keeping every fact of the source without adding any.
Do not prefer a rewrite for being longer or shorter.

Source:
{source}

Rewrite:
{rewrite}

Answer with one integer from 1 to 10 and nothing else."""


class Rewrite(NamedTuple):
    """One sampled rewrite. ``truncated`` means it hit ``MAX_TOKENS`` before the model stopped."""

    text: str
    truncated: bool


class KlSample(NamedTuple):
    """A policy rewrite with its log-ratio log pi(y) - log pi_ref(y), in nats."""

    rewrite: Rewrite
    log_ratio: float


def client(base_url: str, timeout: float = 1800.0, max_retries: int = 0) -> OpenAI:
    """Client for an OpenAI-compatible server.

    A local vLLM server needs no key. A judge server that wants a bearer token reads it from the
    JUDGE_API_KEY environment variable, so the key never sits in a file of this repository.
    """
    key = os.environ.get("JUDGE_API_KEY", "EMPTY")
    return OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=max_retries)


def messages(source: str) -> list[ChatCompletionUserMessageParam]:
    """Build the single-turn policy prompt shared by GRPO, BoN and evaluation."""
    return [{"role": "user", "content": INSTRUCTION.format(source=source)}]


def _rollouts(
    cl: OpenAI, model: str, source: str, n: int, temperature: float, **extra: object
) -> ChatCompletion:
    """Request ``n`` non-thinking rewrites with the rollout settings GRPO uses."""
    return cl.chat.completions.create(
        model=model,
        messages=messages(source),
        n=n,
        max_tokens=MAX_TOKENS,
        temperature=temperature,
        top_p=1.0,
        extra_body=NO_THINKING | UNTRUNCATED | extra,
    )


def _rewrite(choice: Choice) -> Rewrite:
    return Rewrite(choice.message.content or "", choice.finish_reason == "length")


def sample(cl: OpenAI, model: str, source: str, n: int, temperature: float = 1.0) -> list[Rewrite]:
    """Draw ``n`` non-thinking rewrites of ``source`` from the policy server."""
    return [_rewrite(c) for c in _rollouts(cl, model, source, n, temperature).choices]


def sample_with_kl(
    cl: OpenAI, policy: str, reference: str, source: str, n: int, ref_cl: OpenAI | None = None
) -> list[KlSample]:
    """Draw ``n`` rewrites from ``policy`` at temperature 1 and score each under both models.

    The mean ``log_ratio`` is a Monte Carlo estimate of sequence-level KL(policy || reference).
    Both models sit on one vLLM server (base model plus LoRA adapters) and rescore the sampled
    token ids through the same prefill pass. Using the sampler's logprobs for the policy added a
    numerical offset of about 0.3 nats per rewrite (Qwen3-0.6B against itself on vLLM 0.31).
    A full fine-tune needs a server of its own; then ``ref_cl`` rescores the reference.
    """
    ref_cl = ref_cl or cl
    resp = _rollouts(cl, policy, source, n, 1.0, return_token_ids=True)
    prompt_ids = (resp.model_extra or {}).get("prompt_token_ids")
    out = []
    for choice in resp.choices:
        ids = (choice.model_extra or {}).get("token_ids")
        if not prompt_ids or ids is None:
            raise ValueError("server returned no token ids; vLLM needs return_token_ids support")
        log_ratio = _rescore(cl, policy, prompt_ids, ids)
        log_ratio -= _rescore(ref_cl, reference, prompt_ids, ids)
        out.append(KlSample(_rewrite(choice), log_ratio))
    return out


def _rescore(cl: OpenAI, model: str, prompt_ids: list[int], ids: list[int]) -> float:
    """Log-probability under ``model`` of the tokens ``ids`` following ``prompt_ids``."""
    # The one generated token is discarded. Untruncated settings stop vLLM from applying Qwen3's
    # top_k/top_p defaults, whose sampler kernel needs nvcc on hosts without a CUDA toolkit.
    resp = cl.completions.create(
        model=model,
        prompt=prompt_ids + ids,
        max_tokens=1,
        temperature=1.0,
        top_p=1.0,
        extra_body=UNTRUNCATED | {"prompt_logprobs": 0},
    )
    per_pos = (resp.choices[0].model_extra or {})["prompt_logprobs"][len(prompt_ids) :]
    return math.fsum(pos[str(tok)]["logprob"] for pos, tok in zip(per_pos, ids, strict=True))


def ask(cl: OpenAI, model: str, prompt: str, gate: Throttle | None = None, **extra: object) -> str:
    """One deterministic judge call; ``extra`` goes to the server (e.g. reasoning settings).

    A ``gate`` waits for a free slot before the call and counts it (``throttle.Throttle``).
    """
    raw = cl.chat.completions.with_raw_response.create
    create = gate.wrap(raw) if gate else cl.chat.completions.create
    resp = create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        extra_body=extra or None,
    )
    return resp.choices[0].message.content or ""


_LONE_LETTER = re.compile(r"\W*([AB])\W*")
_LABELLED_LETTER = re.compile(
    r"(?i:answer|verdict|choice)\W*(?:(?i:is)\s+)?(?:(?i:rewrite)\s+)?([AB])\b"
)
# "B is easier" opens with a verdict; "A good rewrite ..." opens with the article.
_LEADING_LETTER = re.compile(r"\W*([AB])(?:[.,:;)*]|\s+(?:is|wins)\b)")
_LONE_NUMBER = re.compile(r"\W*(\d+(?:\.\d+)?)\W*")
_LABELLED_NUMBER = re.compile(r"(?i:score|rating)\W*(\d+(?:\.\d+)?)")
_LEADING_NUMBER = re.compile(r"\W*(\d+(?:\.\d+)?)")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_SCALE = re.compile(r"/\s*10\b|\bout of\s*10\b|\b(?:from\s+)?1\s*(?:-|to)\s*10\b")


def _first_found(text: str, lone: re.Pattern[str], labelled: re.Pattern[str]) -> str | None:
    """Return a lone token on the last or first line, else the last labelled one, else None."""
    lines = [line for line in text.strip().splitlines() if line.strip()] or [""]
    for line in (lines[-1], lines[0]):
        if found := lone.fullmatch(line):
            return found.group(1)
    tokens = labelled.findall(text)
    return str(tokens[-1]) if tokens else None


def _letter(text: str) -> str | None:
    """Read the A or B verdict from a judge answer; None when it has no clear verdict."""
    if found := _first_found(text, _LONE_LETTER, _LABELLED_LETTER):
        return found
    lead = _LEADING_LETTER.match(text.strip())
    return lead.group(1) if lead else None


def _rating(text: str) -> float | None:
    """Read a 1-10 rating from a judge answer; None if missing or out of range."""
    text = _SCALE.sub(" ", text)  # "7/10" and "from 1 to 10" must not read as 10 or 1
    found = _first_found(text, _LONE_NUMBER, _LABELLED_NUMBER)
    if found is None and (lead := _LEADING_NUMBER.match(text.strip())):
        found = lead.group(1)  # the prompt asks for the number first: "8. Keeps all 3 dates."
    if found is None and len(numbers := _NUMBER.findall(text)) == 1:
        found = numbers[0]  # "I give it 6."
    value = float(found) if found else math.nan
    return value if 1.0 <= value <= 10.0 else None


def verdicts(
    cl: OpenAI,
    model: str,
    source: str,
    candidate: str,
    reference: str,
    prompt: str = PAIRWISE,
    gate: Throttle | None = None,
    **extra: object,
) -> tuple[str | None, str | None]:
    """Return the judge's letter with the candidate shown as A, then shown as B.

    ``prompt`` is one of ``CRITERIA``. A letter is None when the answer has no readable verdict.
    """
    first = _letter(
        ask(cl, model, prompt.format(source=source, a=candidate, b=reference), gate, **extra)
    )
    second = _letter(
        ask(cl, model, prompt.format(source=source, a=reference, b=candidate), gate, **extra)
    )
    return first, second


def win_score(first: str | None, second: str | None) -> float:
    """Candidate's score over both orders: 1 win, 0.5 split, 0 loss, NaN if a verdict is missing.

    A split with the same letter twice means the judge picked by position.
    """
    if first is None or second is None:
        return math.nan
    return ((first == "A") + (second == "B")) / 2


def panel_vote(scores: Sequence[float]) -> float:
    """Majority vote across judges, each given as its ``win_score``.

    Returns 1 if more judges favour the candidate, 0 if more favour the reference and 0.5 on a tie.
    Judges without a readable verdict abstain; NaN when all of them do.
    """
    read = [s for s in scores if not math.isnan(s)]
    if not read:
        return math.nan
    balance = sum(s > 0.5 for s in read) - sum(s < 0.5 for s in read)
    return 0.5 if balance == 0 else float(balance > 0)


def log_odds(scores: Sequence[float]) -> float:
    """G = ln[(wins + ties/2 + 1/2) / (losses + ties/2 + 1/2)] from scores in {0, 0.5, 1}.

    The added half-pair on each side keeps G finite when every pair is won or lost.
    """
    return float(logit((math.fsum(scores) + 0.5) / (len(scores) + 1))) if scores else math.nan


def rubric(cl: OpenAI, model: str, source: str, rewrite: str, **extra: object) -> float | None:
    """Small-judge rating of a rewrite on a 1-10 scale; None when the answer has no rating."""
    return _rating(ask(cl, model, RUBRIC.format(source=source, rewrite=rewrite), None, **extra))
