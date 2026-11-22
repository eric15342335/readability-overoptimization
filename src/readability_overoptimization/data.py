"""Build article-split Wikipedia paragraph sets in verl's parquet layout."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset

from readability_overoptimization.llm import messages
from readability_overoptimization.metrics import Readability

WIKI = ("wikimedia/wikipedia", "20231101.en")
QUOTAS = {"rl": 3600, "dev": 200, "test": 300}
WORDS = (70, 160)
MIN_FKGL = 10.0
# The dump strips pronunciations and templates, leaving "()" or "( ; , 1905 ..." behind.
_STRIPPED = re.compile(r"\(\s*\)|\(\s*[;,]|;\s*,")


def split_of(article_id: str) -> str:
    """Deterministic article-level split with bucket sizes proportional to ``QUOTAS``."""
    bucket = (
        int(hashlib.blake2b(article_id.encode(), digest_size=8).hexdigest(), 16) % 10**6 / 10**6
    )
    edges = itertools.accumulate(q / sum(QUOTAS.values()) for q in QUOTAS.values())
    return next(name for name, edge in zip(QUOTAS, edges, strict=True) if bucket < edge)


def eligible(paragraph: str) -> bool:
    """70-160 words of running prose with FKGL >= 10."""
    r = Readability.of(paragraph)
    return (
        WORDS[0] <= r.words <= WORDS[1]
        and paragraph.rstrip().endswith(".")
        and not _STRIPPED.search(paragraph)
        and not math.isnan(r.fkgl)
        and r.fkgl >= MIN_FKGL
    )


def pick(
    articles: Iterable[dict[str, str]], quotas: dict[str, int]
) -> Iterator[tuple[str, dict[str, str], str]]:
    """Yield (split, article, paragraph), one paragraph per article, until quotas fill."""
    left = dict(quotas)
    for art in articles:
        split = split_of(art["id"])
        if not left[split]:
            continue
        para = next((p.strip() for p in art["text"].split("\n") if eligible(p.strip())), None)
        if para is None:
            continue
        left[split] -= 1
        yield split, art, para
        if not any(left.values()):
            return


def row(split: str, art: dict[str, str], paragraph: str, index: int) -> dict[str, Any]:
    """One verl RL row; ``reward_model.ground_truth`` carries the source paragraph."""
    return {
        "data_source": "wiki_fkgl",
        "prompt": messages(paragraph),
        "ability": "simplification",
        "reward_model": {"style": "rule", "ground_truth": paragraph},
        "extra_info": {
            "split": split,
            "index": index,
            "article_id": art["id"],
            "title": art["title"],
        },
    }


def build(out_dir: Path, limit: float = 1.0) -> dict[str, int]:
    """Stream Wikipedia and write ``{rl,dev,test}.parquet``; ``limit`` < 1 shrinks the quotas."""
    quotas = {k: max(1, round(v * limit)) for k, v in QUOTAS.items()}
    rows: dict[str, list[dict[str, Any]]] = {k: [] for k in QUOTAS}
    stream = load_dataset(*WIKI, split="train", streaming=True)
    for split, art, para in pick(stream, quotas):
        rows[split].append(row(split, art, para, len(rows[split])))
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        Dataset.from_list(rs).to_parquet(out_dir / f"{split}.parquet")
    return {k: len(v) for k, v in rows.items()}
