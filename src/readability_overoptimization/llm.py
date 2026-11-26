"""Policy sampling and LLM judging over OpenAI-compatible endpoints (vLLM, SGLang).

Retries on rate limits, timeouts and 5xx errors come from the ``openai`` client itself.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from openai import OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionUserMessageParam
from openai.types.chat.chat_completion import Choice
from scipy.special import logit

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


def client(base_url: str, timeout: float = 600.0) -> OpenAI:
    """Client for a local OpenAI-compatible server (no API key)."""
    return OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=5)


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


def sample_with_kl(cl: OpenAI, policy: str, reference: str, source: str, n: int) -> list[KlSample]:
    """Draw ``n`` rewrites from ``policy`` at temperature 1 and score each under both models.

    The mean ``log_ratio`` is a Monte Carlo estimate of the sequence-level KL(policy || reference).
    Both models sit on one vLLM server (base model plus LoRA adapters). The sampled token ids are
    rescored under the policy and under the reference by the same prefill pass. Taking the policy
    side from the sampler's own logprobs instead added a numerical offset (about 0.3 nats per
    rewrite for Qwen3-0.6B against itself on vLLM 0.31) to every estimate.
    """
    resp = _rollouts(cl, policy, source, n, 1.0, return_token_ids=True)
    prompt_ids = (resp.model_extra or {}).get("prompt_token_ids")
    out = []
    for choice in resp.choices:
        ids = (choice.model_extra or {}).get("token_ids")
        if not prompt_ids or ids is None:
            raise ValueError("server returned no token ids; vLLM needs return_token_ids support")
        log_ratio = _rescore(cl, policy, prompt_ids, ids) - _rescore(cl, reference, prompt_ids, ids)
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


def ask(cl: OpenAI, model: str, prompt: str, **extra: object) -> str:
    """One deterministic judge call; ``extra`` goes to the server (e.g. reasoning settings)."""
    resp = cl.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        extra_body=extra or None,
    )
    return resp.choices[0].message.content or ""


def _letter(text: str) -> str | None:
    """Return a lone A or B on the last line, else an A or B opening the answer, else None."""
    lines = text.strip().splitlines() or [""]
    found = re.fullmatch(r"\W*([AB])\W*", lines[-1]) or re.match(r"\W*([AB])\b", text.strip())
    return found.group(1) if found else None


def verdicts(
    cl: OpenAI, model: str, source: str, candidate: str, reference: str, **extra: object
) -> tuple[str | None, str | None]:
    """Return the judge's letter with the candidate shown as A, then shown as B.

    A letter is None when the answer has no readable verdict.
    """
    first = _letter(
        ask(cl, model, PAIRWISE.format(source=source, a=candidate, b=reference), **extra)
    )
    second = _letter(
        ask(cl, model, PAIRWISE.format(source=source, a=reference, b=candidate), **extra)
    )
    return first, second


def win_score(first: str | None, second: str | None) -> float:
    """Candidate's score over both orders: 1 win, 0.5 split, 0 loss, NaN if a verdict is missing.

    A split with the same letter twice means the judge picked a position, not a rewrite.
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


def rubric(cl: OpenAI, model: str, source: str, rewrite: str, **extra: object) -> float:
    """Small-judge training reward on a 1-10 scale: the last score in the answer, else 1."""
    answer = ask(cl, model, RUBRIC.format(source=source, rewrite=rewrite), **extra)
    # Drop the scale itself first, so "7/10" or "7 out of 10" reads as 7, not 10.
    answer = re.sub(r"(/|\bout of)\s*10\b", " ", answer)
    found = re.findall(r"\b(10|[1-9])\b", answer)
    return float(found[-1]) if found else 1.0
