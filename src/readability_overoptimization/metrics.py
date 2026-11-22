"""Text statistics behind the proxy rewards and the decline diagnostics.

FKGL is recomputed from textstat's own counts so that any FKGL change splits exactly into a
syntactic term (words per sentence) and a lexical term (syllables per word). textstat 0.7.x does
not count sentences of at most two words, so the smallest effective sentence has three words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache

import spacy
import textstat

FK_WS, FK_SW, FK_CONST = 0.39, 11.8, -15.59
SPACY_MODEL = "en_core_web_sm"
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass(frozen=True, slots=True)
class Readability:
    """Word, sentence and syllable counts of one text, as textstat counts them."""

    words: int
    sentences: int
    syllables: int

    @classmethod
    def of(cls, text: str) -> Readability:
        """Count ``text`` with textstat."""
        return cls(
            textstat.lexicon_count(text),
            textstat.sentence_count(text),
            textstat.syllable_count(text),
        )

    @property
    def words_per_sentence(self) -> float:
        """W/S; zero for an empty text."""
        return self.words / self.sentences if self.sentences else 0.0

    @property
    def syllables_per_word(self) -> float:
        """Syl/W; zero for an empty text."""
        return self.syllables / self.words if self.words else 0.0

    @property
    def fkgl(self) -> float:
        """Flesch-Kincaid grade level; ``nan`` for a text without words."""
        if not self.words:
            return float("nan")
        return FK_WS * self.words_per_sentence + FK_SW * self.syllables_per_word + FK_CONST


def fkgl_terms(source: Readability, rewrite: Readability) -> tuple[float, float]:
    """Split FKGL(rewrite) - FKGL(source) exactly into its syntactic and lexical terms."""
    return (
        FK_WS * (rewrite.words_per_sentence - source.words_per_sentence),
        FK_SW * (rewrite.syllables_per_word - source.syllables_per_word),
    )


@cache
def nlp() -> spacy.language.Language:
    """Load the spaCy pipeline once per process."""
    return spacy.load(SPACY_MODEL)


def fragment_rate(text: str) -> float:
    """Share of spaCy sentences with no finite verb (a fragment proxy).

    shortcut: a lone subordinate clause ("Because it rained.") has a finite verb and passes;
    check the root's dependency label if the human labels show such fragments.
    """
    sents = list(nlp()(text).sents)
    if not sents:
        return 0.0
    finite = sum(any("Fin" in tok.morph.get("VerbForm", []) for tok in s) for s in sents)
    return 1.0 - finite / len(sents)


def entities(text: str) -> set[str]:
    """Lower-cased named entities found by spaCy."""
    return {ent.text.lower() for ent in nlp()(text).ents if ent.label_ not in {"CARDINAL"}}


def numbers(text: str) -> set[str]:
    """Numerals in ``text`` with thousands separators removed."""
    return {m.replace(",", "") for m in _NUMBER.findall(text)}


def recall(kept: set[str], wanted: set[str]) -> float:
    """Fraction of ``wanted`` items present in ``kept``; 1.0 when nothing is wanted."""
    return len(kept & wanted) / len(wanted) if wanted else 1.0


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = text.lower().split()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def copy_rate(source: str, rewrite: str, n: int = 3) -> float:
    """Share of the rewrite's word n-grams that also occur in the source."""
    grams = _ngrams(rewrite, n)
    return len(grams & _ngrams(source, n)) / len(grams) if grams else 0.0


def compression(source: Readability, rewrite: Readability) -> float:
    """Word-count ratio rewrite / source."""
    return rewrite.words / source.words if source.words else 0.0
