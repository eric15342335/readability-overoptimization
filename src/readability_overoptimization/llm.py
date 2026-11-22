"""Policy sampling and LLM judging over OpenAI-compatible endpoints (vLLM, SGLang).

Retries on rate limits, timeouts and 5xx errors come from the ``openai`` client itself.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from openai import OpenAI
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


def client(base_url: str, timeout: float = 600.0) -> OpenAI:
    """Client for a local OpenAI-compatible server (no API key)."""
    return OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=5)


def messages(source: str) -> list[dict[str, str]]:
    """Build the single-turn policy prompt shared by GRPO, BoN and evaluation."""
    return [{"role": "user", "content": INSTRUCTION.format(source=source)}]


def sample(cl: OpenAI, model: str, source: str, n: int, temperature: float = 1.0) -> list[str]:
    """Draw ``n`` non-thinking rewrites of ``source`` from the policy server."""
    resp = cl.chat.completions.create(
        model=model,
        messages=messages(source),  # type: ignore[arg-type]
        n=n,
        max_tokens=MAX_TOKENS,
        temperature=temperature,
        top_p=1.0,
        extra_body=NO_THINKING | UNTRUNCATED,
    )
    return [c.message.content or "" for c in resp.choices]


def sequence_kl(cl: OpenAI, policy: str, reference: str, source: str, n: int) -> float:
    """Monte Carlo KL(policy || reference) in nats per rewrite, from ``n`` samples at temperature 1.

    Both models sit on one vLLM server (base model plus LoRA adapters). The sampled token ids are
    rescored under the reference, so both log-probabilities refer to the same tokens.
    """
    resp = cl.chat.completions.create(
        model=policy,
        messages=messages(source),  # type: ignore[arg-type]
        n=n,
        max_tokens=MAX_TOKENS,
        temperature=1.0,
        top_p=1.0,
        logprobs=True,
        extra_body=NO_THINKING | UNTRUNCATED | {"return_token_ids": True},
    )
    prompt_ids: list[int] = (resp.model_extra or {})["prompt_token_ids"]
    total = 0.0
    for choice in resp.choices:
        ids: list[int] = (choice.model_extra or {})["token_ids"]
        steps = choice.logprobs.content if choice.logprobs else None
        if not steps or len(steps) != len(ids):
            raise ValueError("policy logprobs missing or not aligned with the sampled token ids")
        logp = math.fsum(t.logprob for t in steps)
        rescored = cl.completions.create(
            model=reference,
            prompt=prompt_ids + ids,
            max_tokens=1,
            extra_body={"prompt_logprobs": 0},
        )
        per_pos = (rescored.choices[0].model_extra or {})["prompt_logprobs"][len(prompt_ids) :]
        logq = math.fsum(pos[str(tok)]["logprob"] for pos, tok in zip(per_pos, ids, strict=True))
        total += logp - logq
    return total / n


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


def pairwise(
    cl: OpenAI, model: str, source: str, candidate: str, reference: str, **extra: object
) -> float:
    """Candidate's score against the reference over both orders: 1 win, 0.5 split, 0 loss.

    Returns NaN when either answer has no readable verdict, so one bad reply cannot stop a run.
    """
    first = _letter(
        ask(cl, model, PAIRWISE.format(source=source, a=candidate, b=reference), **extra)
    )
    second = _letter(
        ask(cl, model, PAIRWISE.format(source=source, a=reference, b=candidate), **extra)
    )
    if first is None or second is None:
        return math.nan
    return ((first == "A") + (second == "B")) / 2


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
