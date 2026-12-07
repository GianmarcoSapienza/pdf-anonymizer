"""Replace the PII found by analyzer.py with placeholders like <PERSON>."""

from dataclasses import dataclass

from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

# "replace" without a new value writes the entity type: "<PERSON>", "<IBAN_CODE>".
# Keeping the type (instead of a generic "***") leaves the text readable for
# an LLM: it still knows that a person or an IBAN was there.
REPLACE_WITH_TYPE = {"DEFAULT": OperatorConfig("replace")}


@dataclass(frozen=True)
class AnonymizedText:
    """The anonymized text and the types of the PII actually replaced."""

    text: str
    # After duplicates are resolved: may be shorter than the analyzer results
    # (e.g. the URL found inside an email is dropped, not replaced twice).
    replaced_types: list[str]


def anonymize(text: str, results: list[RecognizerResult]) -> AnonymizedText:
    """Replace every PII span with <ENTITY_TYPE>.

    Overlapping results are resolved by Presidio: a span contained in another
    is dropped (the URL inside an email), on the same span the higher score
    wins, and partially overlapping spans are all replaced, so no character
    of a detected PII is left visible.
    """
    if not results:
        return AnonymizedText(text=text, replaced_types=[])
    # The engine has no model to load, so creating it per call costs nothing
    # and keeps this a plain function with no hidden state.
    engine = AnonymizerEngine()
    anonymized = engine.anonymize(
        text=text,
        analyzer_results=results,
        operators=REPLACE_WITH_TYPE,
    )
    # Presidio lists replacements from the end of the text backwards;
    # we sort them so the types follow the reading order.
    items = sorted(anonymized.items, key=lambda item: item.start)
    return AnonymizedText(
        text=anonymized.text,
        replaced_types=[item.entity_type for item in items],
    )
