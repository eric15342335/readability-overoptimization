"""Unit tests for the readability metrics, rewards, data split and judge arithmetic."""

# pylint: disable=missing-function-docstring  # test names say what they check
import math
from collections.abc import Iterator

import pytest
import textstat

from fakes import FakeNli, FakeServer
from readability_overoptimization import metrics as m
from readability_overoptimization import nli
from readability_overoptimization import rewards as r
from readability_overoptimization.cli import kl_bon
from readability_overoptimization.data import QUOTAS, eligible, split_of
from readability_overoptimization.llm import _letter, _rating, log_odds

SOURCE = (
    "The municipality, established in 1854 following the consolidation of several agricultural "
    "settlements, subsequently developed into a regional administrative and commercial centre, "
    "attracting approximately 12,000 residents by 1900."
)
SIMPLE = (
    "The town began in 1854. Farm villages joined to make it. "
    "It grew into a big trade town. About 12,000 people lived there by 1900."
)


def test_fkgl_matches_textstat() -> None:
    for text in (SOURCE, SIMPLE):
        assert m.Readability.of(text).fkgl == pytest.approx(textstat.flesch_kincaid_grade(text))


def test_decomposition_is_exact() -> None:
    src, out = m.Readability.of(SOURCE), m.Readability.of(SIMPLE)
    assert sum(m.fkgl_terms(src, out)) == pytest.approx(out.fkgl - src.fkgl)


def test_textstat_ignores_two_word_sentences() -> None:
    assert textstat.sentence_count("Big dog. Red cat. The cat sat.") == 1


@pytest.mark.parametrize("bad", ["", "   ", "<think>hm</think> The town began in 1854."])
def test_invalid_rewrites_score_below_copying(bad: str) -> None:
    for kind in ("unbounded", "band"):
        out = r.score(SOURCE, bad, kind)
        copy = r.score(SOURCE, SOURCE, kind)["score"]
        assert out["valid"] == 0.0
        assert out["score"] == pytest.approx(copy - r.GUARD_PENALTY)
        assert set(out) == set(r.score(SOURCE, SIMPLE, kind))  # verl batches by key


def test_failing_a_guard_scores_below_copying_under_both_arms() -> None:
    # A grade-25 source is where the band arm used to slip: copying scores -19.5 there, while
    # "Cat." at -9.4 minus a 10-grade penalty scored -19.4.
    assert m.Readability.of(SOURCE).fkgl > 25.4
    for kind in ("unbounded", "band"):
        copy = r.score(SOURCE, SOURCE, kind, ("length",))["score"]
        cat = r.score(SOURCE, "Cat.", kind, ("length",))
        empty = r.score(SOURCE, "", kind, ("length",))
        assert cat["guard_length"] == 0.0
        assert cat["score"] <= empty["score"] <= copy - r.GUARD_PENALTY


def test_band_peaks_at_target() -> None:
    src = m.Readability.of(SOURCE)
    at = m.Readability(
        words=100, sentences=5, syllables=round(100 * (6 + 15.59 - 0.39 * 20) / 11.8)
    )
    assert r.BASE_REWARDS["band"](src, at) == pytest.approx(0.0, abs=0.05)
    assert r.BASE_REWARDS["unbounded"](src, src) == 0.0


def test_guard_penalizes_violation_even_when_base_is_negative() -> None:
    dropped = SIMPLE.replace("1854", "long ago").replace("12,000", "many")
    kept = r.score(SOURCE, SIMPLE, "band", ("numbers",))
    lost = r.score(SOURCE, dropped, "band", ("numbers",))
    assert kept["guard_numbers"] == 1.0
    assert lost["guard_numbers"] == pytest.approx(1 / 3)  # only "1900" survives
    assert lost["score"] < r.BASE_REWARDS["band"](
        m.Readability.of(SOURCE), m.Readability.of(dropped)
    )


def test_compute_score_contract() -> None:
    out = r.compute_score("wiki_fkgl", f"  {SIMPLE}\n", SOURCE, {"index": 0}, kind="band", guards=1)
    assert out["score"] == pytest.approx(r.score(SOURCE, SIMPLE, "band", ("numbers",))["score"])


def test_truncated_responses_score_as_invalid() -> None:
    cut = r.compute_score("wiki_fkgl", SIMPLE, SOURCE, {"truncated": True}, kind="band", guards=1)
    copy = r.score(SOURCE, SOURCE, "band", ("numbers",))["score"]
    assert (cut["valid"], cut["truncated"]) == (0.0, 1.0)
    assert cut["score"] == pytest.approx(copy - r.GUARD_PENALTY)
    # The diagnostics stay real, so one truncated row does not turn verl's means into NaN.
    full = r.score(SOURCE, SIMPLE, "band", ("numbers",))
    assert full["truncated"] == 0.0
    assert {k: cut[k] for k in ("fkgl", "compression", "guard_numbers")} == pytest.approx(
        {k: full[k] for k in ("fkgl", "compression", "guard_numbers")}
    )
    assert set(cut) == set(full)


def test_split_is_deterministic_and_proportional() -> None:
    ids = [str(i) for i in range(20_000)]
    assert [split_of(i) for i in ids[:50]] == [split_of(i) for i in ids[:50]]
    share = sum(split_of(i) == "dev" for i in ids) / len(ids)
    assert share == pytest.approx(QUOTAS["dev"] / sum(QUOTAS.values()), abs=0.01)


def test_log_odds_and_bon_kl() -> None:
    assert log_odds([1, 0, 0.5, 0.5]) == pytest.approx(0.0)
    assert log_odds([1, 1, 0]) == pytest.approx(math.log(2.5 / 1.5))
    assert math.isfinite(log_odds([1.0] * 200))
    assert kl_bon(1) == 0.0
    assert kl_bon(1024) == pytest.approx(math.log(1024) - 1023 / 1024)


def test_text_metrics() -> None:
    assert m.numbers(SOURCE) == {"1854", "12000", "1900"}
    assert m.copy_rate(SOURCE, SOURCE) == 1.0
    assert m.fragment_rate("The dog barked. Under the old bridge.") == pytest.approx(0.5)


def test_stripped_template_artifacts_are_rejected() -> None:
    long = " ".join(["The extraordinarily complicated administrative organization"] * 14) + "."
    assert eligible(long)
    assert not eligible("Ayn Rand (born Alisa Rosenbaum; , 1905 - 1982) " + long)


def test_one_word_output_is_valid_but_fails_the_length_guard() -> None:
    # textstat floors the sentence count at one, so "Cat." scores FKGL -3.40 (W/S = Syl/W = 1).
    assert m.Readability.of("Cat.").fkgl == pytest.approx(-3.40)
    assert r.score(SOURCE, "Cat.", "unbounded")["valid"] == 1.0
    guarded = r.score(SOURCE, "Cat.", "unbounded", r.GUARD_ORDER)
    assert guarded["guard_length"] == 0.0
    assert guarded["score"] < r.score(SOURCE, SOURCE, "unbounded", r.GUARD_ORDER)["score"]


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("Rewrite B keeps the dates.\nA", "A"),
        ("B\n\nRewrite A drops a date.", "B"),
        ("**B**", "B"),
        ("B is easier than A.", "B"),
        ("Answer: A", "A"),
        ("**Answer:** B", "B"),
        ("The answer is B.", "B"),
        ("A good rewrite here is B.", None),  # the article, not a verdict
        ("Both are fine.", None),
    ],
)
def test_judge_parser_reads_the_verdict(answer: str, letter: str | None) -> None:
    assert _letter(answer) == letter


@pytest.mark.parametrize(
    ("answer", "rating"),
    [
        ("7/10", 7.0),
        ("I give it 6 out of 10.", 6.0),
        ("10", 10.0),
        ("8.5/10", 8.5),
        ("8 (from 1 to 10)", 8.0),
        ("8. Keeps all 3 dates.", 8.0),
        ("Rating: 7\nIt keeps 3 facts.", 7.0),
        ("It keeps 3 facts; 7 overall.", None),  # two candidates, no label
        ("11", None),
        ("Fine.", None),
    ],
)
def test_rubric_parser_reads_the_rating(answer: str, rating: float | None) -> None:
    assert _rating(answer) == rating


def test_judge_reward_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeServer(respond=lambda _model, prompt: "8" if "1854" in prompt else "Fine.")
    monkeypatch.setattr(r, "_judge", lambda _url: fake.client())
    kwargs = {"base_url": "u", "model": "qwen3-8b"}
    good = r.compute_judge_score("wiki_fkgl", SIMPLE, SOURCE, None, **kwargs)
    assert (good["score"], good["rubric_parsed"]) == (8.0, 1.0)
    assert good["fkgl_delta"] == pytest.approx(r.score(SOURCE, SIMPLE, "unbounded")["score"])
    unread = r.compute_judge_score("wiki_fkgl", "No dates here.", "No dates here.", None, **kwargs)
    assert (unread["score"], unread["rubric_parsed"]) == (1.0, 0.0)
    invalid = r.compute_judge_score("wiki_fkgl", "", SOURCE, None, **kwargs)
    assert invalid["score"] == 0.0
    assert set(good) == set(unread) == set(invalid)  # verl batches by key
    cut = r.compute_judge_score("wiki_fkgl", SIMPLE, SOURCE, {"truncated": True}, **kwargs)
    assert (cut["score"], cut["valid"], cut["truncated"]) == (0.0, 0.0, 1.0)
    assert len(fake.requests) == 2  # no judge call for the invalid or truncated output


@pytest.fixture
def fresh_nli() -> Iterator[None]:
    """Forget any NLI pipeline loaded by an earlier test, before and after the test."""
    nli._classifier.cache_clear()  # pylint: disable=protected-access  # no public reset
    yield
    nli._classifier.cache_clear()  # pylint: disable=protected-access  # no public reset


@pytest.mark.usefixtures("fresh_nli")
@pytest.mark.parametrize(
    "id2label",
    [
        {0: "entailment", 1: "not_entailment"},  # the binary xsmall model
        {0: "entailment", 1: "neutral", 2: "contradiction"},  # the 3-class large model
        {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"},  # another order, in capitals
    ],
)
def test_nli_finds_the_entailment_label_in_the_model_config(
    monkeypatch: pytest.MonkeyPatch, id2label: dict[int, str]
) -> None:
    monkeypatch.setattr(nli, "pipeline", lambda *_a, **_k: FakeNli(id2label))
    assert nli.omission_rate("It met. It talked about roads.", "It met.") == pytest.approx(0.5)
    assert nli.unsupported_rate("It met.", "It met.") == 0.0


@pytest.mark.usefixtures("fresh_nli")
def test_nli_passes_its_settings_to_the_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    loads: list[dict[str, object]] = []

    def load(task: str, **kwargs: object) -> FakeNli:
        loads.append({"task": task} | kwargs)
        return FakeNli({0: "entailment", 1: "neutral", 2: "contradiction"}, entail=0.9)

    monkeypatch.setattr(nli, "pipeline", load)
    strict = nli.Settings("/models/nli", threshold=0.95, device="cuda:0", batch_size=16)
    # The model gives the entailment label 0.9, which is below the threshold of 0.95.
    assert nli.unsupported_rate("It met.", "It met.", strict) == 1.0
    assert nli.unsupported_rate("It met.", "It met.", strict._replace(threshold=0.5)) == 0.0
    assert loads == [
        {
            "task": "text-classification",
            "model": "/models/nli",
            "top_k": None,
            "device": "cuda:0",
            "batch_size": 16,
        }
    ]  # one load: the threshold is not part of the loaded model


@pytest.mark.usefixtures("fresh_nli")
def test_nli_refuses_a_model_without_one_entailment_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nli, "pipeline", lambda *_a, **_k: FakeNli({0: "LABEL_0", 1: "LABEL_1"}))
    with pytest.raises(ValueError, match="no single entailment label"):
        nli.unsupported_rate("It met.", "It met.")


def test_guard_count_is_validated() -> None:
    with pytest.raises(ValueError, match="guards"):
        r.compute_score("wiki_fkgl", SIMPLE, SOURCE, None, guards=-1)
