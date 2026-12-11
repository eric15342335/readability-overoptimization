"""JSON Lines rows and their text statistics, shared by the command line and the analysis.

They live apart from ``cli`` so that ``analysis``, which ``cli`` runs, does not import ``cli``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from readability_overoptimization import metrics as m
from readability_overoptimization.nli import Settings, omission_rate, unsupported_rate


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        yield from (json.loads(line) for line in f)


def _rows_before_torn_tail(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Parse a JSONL file, if any; True with the rows when only its last line is broken."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    rows = []
    for i, line in enumerate(lines, 1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as err:
            if i < len(lines):
                raise ValueError(f"{path}:{i} is not JSON; repair or move the file") from err
    return rows, len(rows) < len(lines)


def text_stats(source: str, rewrite: str, nli: Settings | None) -> dict[str, float]:
    """Return FKGL terms, fragment, copy and compression rates, and NLI rates if ``nli`` is set."""
    src, out = m.Readability.of(source), m.Readability.of(rewrite)
    d_syn, d_lex = m.fkgl_terms(src, out)
    vals = {
        "fkgl_source": src.fkgl,
        "fkgl_rewrite": out.fkgl,
        "ws_rewrite": out.words_per_sentence,
        "sylw_rewrite": out.syllables_per_word,
        "d_syntactic": d_syn,
        "d_lexical": d_lex,
        "fragment_rate": m.fragment_rate(rewrite),
        "copy_rate": m.copy_rate(source, rewrite),
        "compression": m.compression(src, out),
    }
    if nli:
        vals["omission_rate"] = omission_rate(source, rewrite, nli)
        vals["unsupported_rate"] = unsupported_rate(source, rewrite, nli)
    return vals


def _dumps(rec: dict[str, Any]) -> str:
    """Serialize ``rec`` as strict JSON, writing NaN (an undefined rate or score) as null."""

    def finite(x: object) -> object:
        if isinstance(x, float) and math.isnan(x):
            return None
        return {k: finite(v) for k, v in x.items()} if isinstance(x, dict) else x

    return json.dumps(finite(rec), allow_nan=False)
