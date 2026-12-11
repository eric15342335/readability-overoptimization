"""Rewrite every source of a pi_0 rewrites file with a large teacher model, in the judge's schema.

Each row of ``--references`` (for example a ``test-pi0.jsonl``) gives a ``source`` and its fixed
pi_0 ``reference``. The teacher gets the policy prompt (``llm.messages``) once per source, at the
temperature and top_p the checkpoint evaluation samples with (1.0 and 1.0), with no extra body, so
a model that thinks may think. The output rows keep the reference file's order and hold ``kind``,
``n``, ``kl`` (null: no KL to pi_0 exists for another model), ``source``, ``rewrite``,
``truncated`` and ``reference``, so ``readability-overoptimization judge`` reads them unchanged.

    uv run python scripts/teacher_rewrites.py --base-url URL --model NAME \
        --references test-pi0.jsonl --out test-teacher.jsonl [--kind teacher-NAME] [--workers 16]

The API key comes from JUDGE_API_KEY (see ``llm.client``). Appends to ``--out`` and skips sources
it already holds, so a killed run resumes; once every source is done, the file is put back into the
reference order.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

from readability_overoptimization import llm
from readability_overoptimization.cli import _complete_rows, _write_rows
from readability_overoptimization.rows import _jsonl


def rewrite(
    cl: OpenAI, model: str, source: str, temperature: float, max_tokens: int
) -> llm.Rewrite:
    """One teacher rewrite of ``source``; ``truncated`` when it hit ``max_tokens``."""
    resp = cl.chat.completions.create(
        model=model,
        messages=llm.messages(source),
        temperature=temperature,
        top_p=1.0,
        max_tokens=max_tokens,
    )
    choice = resp.choices[0]
    return llm.Rewrite((choice.message.content or "").strip(), choice.finish_reason == "length")


def run(args: argparse.Namespace) -> None:
    """Rewrite every missing source and append each row as soon as it comes back."""
    references = {r["source"]: r["reference"] for r in _jsonl(args.references)}
    rows = _complete_rows(args.out)
    done = {r["source"] for r in rows}
    todo = [s for s in references if s not in done]
    cl = llm.client(args.base_url)
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as f:
        tasks = {
            pool.submit(rewrite, cl, args.model, s, args.temperature, args.max_tokens): s
            for s in todo
        }
        for task in as_completed(tasks):
            source = tasks[task]
            y = task.result()
            rec: dict[str, Any] = {"kind": args.kind, "n": 1, "kl": None, "source": source}
            rec |= {"rewrite": y.text, "truncated": y.truncated, "reference": references[source]}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rows.append(rec)
    by_source = {r["source"]: r for r in rows}
    if set(references) <= set(by_source):
        _write_rows(args.out, [by_source[s] for s in references])
    print(f"Rewrote {len(todo)}; {len(done)} were already in {args.out}")


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and write the teacher rewrites."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint, /v1.")
    parser.add_argument("--model", required=True, help="Served teacher model name.")
    parser.add_argument("--references", type=Path, required=True, help="pi_0 rewrites JSONL.")
    parser.add_argument("--out", type=Path, required=True, help="Teacher rewrites JSONL; resumed.")
    parser.add_argument("--kind", default="teacher", help="Group name stored in every row.")
    parser.add_argument("--workers", type=int, default=16, help="Requests at the same time.")
    parser.add_argument("--temperature", type=float, default=1.0, help="As in evaluate.")
    parser.add_argument("--max-tokens", type=int, default=16384, help="Reasoning plus answer.")
    main_args = parser.parse_args(argv)
    run(main_args)


if __name__ == "__main__":
    main()
