"""Tests for src/recognizers.py.

Recognizers are called directly (nlp_artifacts=None), without an NLP model:
rule-based recognizers do not need one, and this keeps the tests fast.
All PII below is fake or a published test value.
"""

import pytest

from src.recognizers import SUPPORTED_LANGUAGES, NlBsnRecognizer, build_recognizers


def find_entities(text: str, language: str = "en") -> dict[str, float]:
    """Run every recognizer and return {matched text: best score} per entity type."""
    found: dict[str, float] = {}
    for recognizer in build_recognizers(language):
        results = recognizer.analyze(
            text, entities=recognizer.supported_entities, nlp_artifacts=None
        )
        for result in results:
            key = f"{result.entity_type}:{text[result.start:result.end]}"
            found[key] = max(found.get(key, 0.0), result.score)
    return found


def test_unsupported_language_raises() -> None:
    with pytest.raises(ValueError):
        build_recognizers("fr")


@pytest.mark.parametrize("language", SUPPORTED_LANGUAGES)
def test_recognizers_match_requested_language(language: str) -> None:
    # Presidio silently skips recognizers of another language,
    # so a mismatch here would mean PII is never searched for.
    for recognizer in build_recognizers(language):
        assert recognizer.supported_language == language


def test_valid_ibans_found_with_spaces() -> None:
    found = find_entities(
        "Pay to GB82 WEST 1234 5698 7654 32 or IT60 X054 2811 1010 0000 0123 456."
    )

    assert found["IBAN_CODE:GB82 WEST 1234 5698 7654 32"] == 1.0
    assert found["IBAN_CODE:IT60 X054 2811 1010 0000 0123 456"] == 1.0


def test_iban_with_wrong_checksum_rejected() -> None:
    # Same IBAN with check digits 00: fails Modulo 97, so it is not an IBAN.
    found = find_entities("Reference GB00 WEST 1234 5698 7654 32")

    assert not any(key.startswith("IBAN_CODE") for key in found)


def test_italian_fiscal_code() -> None:
    found = find_entities("CF: RSSMRA85T10A562S, typo: RSSMRA85T10A562X")

    assert found["IT_FISCAL_CODE:RSSMRA85T10A562S"] == 1.0
    # Presidio keeps a code with a wrong check letter at low confidence.
    # Good for recall: an OCR misread of one letter must not leak the code.
    assert found["IT_FISCAL_CODE:RSSMRA85T10A562X"] < 1.0


def test_dutch_bsn_valid_formats() -> None:
    found = find_entities("BSN 111222333, written as 1234.56.782")

    assert found["NL_BSN:111222333"] == 1.0
    assert found["NL_BSN:1234.56.782"] == 1.0


def test_dutch_bsn_invalid_rejected() -> None:
    found = find_entities("Number 123456789")

    assert "NL_BSN:123456789" not in found


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        ("111222333", True),
        ("123456782", True),
        ("1234 56 782", True),  # separators are ignored
        ("123456789", False),  # fails the 11-proef
        ("000000000", False),  # sum 0 is divisible by 11 but not a real BSN
        ("12345678", False),  # wrong length
    ],
)
def test_bsn_eleven_proef(number: str, expected: bool) -> None:
    assert NlBsnRecognizer().validate_result(number) is expected


def test_email_and_phones() -> None:
    found = find_entities(
        "Mail john.miller@example.com, call +44 20 7946 0958 or 06 1234 5678"
    )

    assert found["EMAIL_ADDRESS:john.miller@example.com"] == 1.0
    assert "PHONE_NUMBER:+44 20 7946 0958" in found
    # Italian number without +39: found only because IT is in PHONE_REGIONS.
    assert "PHONE_NUMBER:06 1234 5678" in found


def test_case_numbers() -> None:
    found = find_entities("Application no. 36110/97, joined with 4451/70.")

    assert "CASE_NUMBER:36110/97" in found
    assert "CASE_NUMBER:4451/70" in found


@pytest.mark.parametrize("text", ["on 12/05/1998", "on 1998/05/12", "ratio 10/20"])
def test_dates_and_ratios_are_not_case_numbers(text: str) -> None:
    assert not any(key.startswith("CASE_NUMBER") for key in find_entities(text))


def test_plain_text_has_no_pii() -> None:
    found = find_entities("The invoice was approved by the board in March.")

    assert found == {}
