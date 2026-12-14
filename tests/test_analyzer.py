"""Tests for src/analyzer.py.

Loading models is slow, so each backend is loaded once per test module
(scope="module"). GLiNER tests are skipped if the model is not downloaded.
All PII below is fake.
"""

import pytest
from huggingface_hub import try_to_load_from_cache

from src.analyzer import GLINER_LABELS, GLINER_MODEL, PiiAnalyzer

TEXT = (
    "Customer John Miller lives at 221B Baker Street, London. "
    "Phone: +44 20 7946 0958, email john.miller@example.com, "
    "IBAN GB82 WEST 1234 5698 7654 32."
)

gliner_missing = try_to_load_from_cache(GLINER_MODEL, "gliner_config.json") is None


def found_spans(analyzer: PiiAnalyzer, text: str) -> set[tuple[str, str]]:
    """Return {(entity type, matched text)} for easy assertions."""
    return {(r.entity_type, text[r.start:r.end]) for r in analyzer.analyze(text)}


@pytest.fixture(scope="module")
def spacy_analyzer() -> PiiAnalyzer:
    return PiiAnalyzer(backend="spacy")


@pytest.fixture(scope="module")
def gliner_analyzer() -> PiiAnalyzer:
    if gliner_missing:
        pytest.skip("GLiNER missing: run python scripts/download_models.py")
    return PiiAnalyzer(backend="gliner")


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError):
        PiiAnalyzer(backend="bert")


def test_language_without_model_raises() -> None:
    with pytest.raises(ValueError):
        PiiAnalyzer(language="it")


def test_rules_are_active(spacy_analyzer: PiiAnalyzer) -> None:
    # The recognizers from recognizers.py must reach the engine.
    found = found_spans(spacy_analyzer, TEXT)

    assert ("IBAN_CODE", "GB82 WEST 1234 5698 7654 32") in found
    assert ("EMAIL_ADDRESS", "john.miller@example.com") in found
    assert ("PHONE_NUMBER", "+44 20 7946 0958") in found


def test_spacy_finds_person(spacy_analyzer: PiiAnalyzer) -> None:
    assert ("PERSON", "John Miller") in found_spans(spacy_analyzer, TEXT)


def test_context_word_raises_phone_score(spacy_analyzer: PiiAnalyzer) -> None:
    # Same number, with and without the context word "Phone".
    # This only works inside the engine, where spaCy provides lemmas.
    def phone_score(text: str) -> float:
        return max(
            r.score for r in spacy_analyzer.analyze(text)
            if r.entity_type == "PHONE_NUMBER"
        )

    assert phone_score("Phone: +44 20 7946 0958") > phone_score("Ref +44 20 7946 0958")


def test_results_sorted_by_position(spacy_analyzer: PiiAnalyzer) -> None:
    starts = [r.start for r in spacy_analyzer.analyze(TEXT)]

    assert starts == sorted(starts)


def test_gliner_finds_person_and_rules(gliner_analyzer: PiiAnalyzer) -> None:
    found = found_spans(gliner_analyzer, TEXT)

    assert ("PERSON", "John Miller") in found
    # Same rules as the spaCy backend.
    assert ("IBAN_CODE", "GB82 WEST 1234 5698 7654 32") in found


def test_gliner_finds_clock_time(gliner_analyzer: PiiAnalyzer) -> None:
    # Times have their own GLiNER label: "date" alone does not catch them.
    text = "The meeting with John Miller starts at 10:30 AM."

    found = found_spans(gliner_analyzer, text)

    assert any(type_ == "DATE_TIME" and "10:30" in value for type_, value in found)


def test_gliner_backend_does_not_use_spacy_ner(gliner_analyzer: PiiAnalyzer) -> None:
    # Fair comparison: with GLiNER, no result may come from spaCy's NER.
    recognizers = {
        r.recognition_metadata["recognizer_name"]
        for r in gliner_analyzer.analyze(TEXT)
    }

    assert "SpacyRecognizer" not in recognizers
    assert "GLiNERRecognizer" in recognizers


def test_gliner_only_returns_its_own_labels(gliner_analyzer: PiiAnalyzer) -> None:
    # Phones, IBANs, emails must come from the rules, never from GLiNER:
    # otherwise the two backends would not share identical rules.
    gliner_types = {
        r.entity_type
        for r in gliner_analyzer.analyze(TEXT)
        if r.recognition_metadata["recognizer_name"] == "GLiNERRecognizer"
    }

    assert gliner_types <= set(GLINER_LABELS.values())
