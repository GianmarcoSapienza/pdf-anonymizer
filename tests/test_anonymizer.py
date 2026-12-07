"""Tests for src/anonymizer.py.

Most tests build RecognizerResult objects by hand, so they check the
replacement logic alone, fast and without models. The last test runs the
real analyzer (spaCy) to check the two modules work together.
All PII below is fake.
"""

import pytest
from presidio_analyzer import RecognizerResult

from src.anonymizer import anonymize


def result(entity_type: str, text: str, span: str, score: float) -> RecognizerResult:
    """Build a result for the first occurrence of `span` inside `text`."""
    start = text.index(span)
    return RecognizerResult(entity_type, start, start + len(span), score)


def test_replaces_with_entity_type() -> None:
    text = "Pay John Miller on GB82 WEST 1234 5698 7654 32."
    results = [
        result("PERSON", text, "John Miller", 0.85),
        result("IBAN_CODE", text, "GB82 WEST 1234 5698 7654 32", 1.0),
    ]

    anonymized = anonymize(text, results)

    assert anonymized.text == "Pay <PERSON> on <IBAN_CODE>."
    assert anonymized.replaced_types == ["PERSON", "IBAN_CODE"]


def test_no_results_returns_text_unchanged() -> None:
    anonymized = anonymize("Nothing to hide here.", [])

    assert anonymized.text == "Nothing to hide here."
    assert anonymized.replaced_types == []


def test_span_inside_another_is_dropped() -> None:
    # Known duplicate: the URL recognizer also matches "john.mil" in an email.
    text = "Mail john.miller@example.com today"
    results = [
        result("EMAIL_ADDRESS", text, "john.miller@example.com", 1.0),
        result("URL", text, "john.mil", 0.5),
        result("URL", text, "example.com", 0.5),
    ]

    anonymized = anonymize(text, results)

    assert anonymized.text == "Mail <EMAIL_ADDRESS> today"
    # Three analyzer results, but only one replacement.
    assert anonymized.replaced_types == ["EMAIL_ADDRESS"]


def test_same_span_higher_score_wins() -> None:
    # Known duplicate: a Partita IVA also looks like a phone number.
    text = "P.IVA 01114601006"
    results = [
        result("IT_VAT_CODE", text, "01114601006", 1.0),
        result("PHONE_NUMBER", text, "01114601006", 0.4),
    ]

    assert anonymize(text, results).text == "P.IVA <IT_VAT_CODE>"


def test_partial_overlap_hides_every_character() -> None:
    # Two different types overlapping halfway: both are replaced,
    # so nothing of "221B Baker Street, London" stays visible.
    text = "at 221B Baker Street, London today"
    results = [
        result("PERSON", text, "221B Baker Street", 0.6),
        result("LOCATION", text, "Street, London", 0.9),
    ]

    anonymized = anonymize(text, results).text

    for leaked in ("221B", "Baker", "Street", "London"):
        assert leaked not in anonymized


@pytest.fixture(scope="module")
def anonymized_by_pipeline() -> str:
    # Integration check: real analyzer results go straight into anonymize().
    # Imported here so the fast tests above do not need spaCy at all.
    from src.analyzer import PiiAnalyzer

    text = (
        "Customer John Miller, phone +44 20 7946 0958, "
        "email john.miller@example.com, IBAN GB82 WEST 1234 5698 7654 32."
    )
    analyzer = PiiAnalyzer(backend="spacy")
    return anonymize(text, analyzer.analyze(text)).text


@pytest.mark.parametrize(
    "pii",
    ["John Miller", "john.miller@example.com", "+44 20 7946 0958", "GB82 WEST 1234 5698 7654 32"],
)
def test_end_to_end_no_pii_left(anonymized_by_pipeline: str, pii: str) -> None:
    assert pii not in anonymized_by_pipeline
