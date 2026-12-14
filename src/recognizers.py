"""Rule-based PII recognizers: fixed formats verified with checksums.

This module only builds the list of recognizers. analyzer.py registers
them next to the NER model (spaCy or GLiNER): both experiments get the
exact same rules, so any difference we measure comes from the model alone.
"""

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    EmailRecognizer,
    IbanRecognizer,
    IpRecognizer,
    ItFiscalCodeRecognizer,
    ItVatCodeRecognizer,
    PhoneRecognizer,
    UrlRecognizer,
)

# Languages of our datasets (ai4privacy subsets and TAB).
SUPPORTED_LANGUAGES = ("en", "it", "nl")

# Countries whose phone formats we accept even without an international
# prefix (e.g. "06 1234 5678" for Italy). Presidio's default list has no IT/NL.
PHONE_REGIONS = ("GB", "US", "IT", "NL", "DE", "FR")


class NlBsnRecognizer(PatternRecognizer):
    """Dutch citizen service number (BSN): 9 digits passing the 11-proef."""

    PATTERNS = [
        # Low base score: any 9-digit number matches this regex.
        # The checksum below is what makes a match trustworthy.
        Pattern("BSN (plain)", r"\b\d{9}\b", 0.3),
        # Common written formats: 1234.56.782 and 1234 56 782.
        Pattern("BSN (grouped)", r"\b\d{4}[. ]\d{2}[. ]\d{3}\b", 0.3),
    ]
    CONTEXT = ["bsn", "burgerservicenummer", "sofinummer", "citizen service number"]

    def __init__(self, supported_language: str = "nl"):
        super().__init__(
            supported_entity="NL_BSN",
            patterns=self.PATTERNS,
            context=self.CONTEXT,
            supported_language=supported_language,
        )

    def validate_result(self, pattern_text: str) -> bool:
        """Apply the 11-proef: weighted digit sum must be divisible by 11."""
        digits = [int(char) for char in pattern_text if char.isdigit()]
        if len(digits) != 9:
            return False
        # Weights 9, 8, ..., 2 for the first eight digits and -1 for the last.
        weights = [9, 8, 7, 6, 5, 4, 3, 2, -1]
        total = sum(digit * weight for digit, weight in zip(digits, weights))
        # A random 9-digit number passes with ~1/11 probability. We accept
        # these false positives: hiding a harmless number costs little,
        # missing a real BSN is a data breach.
        return total != 0 and total % 11 == 0


class CaseNumberRecognizer(PatternRecognizer):
    """Application numbers of the European Court of Human Rights: 36110/97.

    A case number looks harmless, but searching it online gives the full
    judgment with the person's name: in TAB it must be hidden.
    This format is specific to that court; other courts need other patterns.
    """

    PATTERNS = [
        # The lookarounds reject longer sequences such as dates (12/05/1998).
        # There is no checksum to verify, hence the low score: when another
        # rule with a checksum matches the same text, that one wins.
        Pattern("ECHR application number", r"(?<![\d/])\d{3,5}/\d{2}(?![\d/])", 0.4),
    ]
    CONTEXT = ["application", "case", "no"]

    def __init__(self, supported_language: str = "en"):
        super().__init__(
            supported_entity="CASE_NUMBER",
            patterns=self.PATTERNS,
            context=self.CONTEXT,
            supported_language=supported_language,
        )


def build_recognizers(language: str = "en") -> list[EntityRecognizer]:
    """Return the rule-based recognizers for documents in `language`."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language!r}. Use one of {SUPPORTED_LANGUAGES}"
        )

    # Presidio runs only the recognizers registered for the document's language,
    # so each one is created with supported_language=language.
    # National IDs (Italian, Dutch) are included for every language on purpose:
    # an English contract can still contain an Italian Codice Fiscale, and
    # recall matters more than the small cost of a few extra regex checks.
    return [
        EmailRecognizer(supported_language=language),
        IbanRecognizer(supported_language=language),  # validates Modulo 97
        CreditCardRecognizer(supported_language=language),  # validates Luhn
        PhoneRecognizer(supported_language=language, supported_regions=PHONE_REGIONS),
        UrlRecognizer(supported_language=language),
        IpRecognizer(supported_language=language),
        ItFiscalCodeRecognizer(supported_language=language),  # validates check letter
        ItVatCodeRecognizer(supported_language=language),  # validates check digit
        NlBsnRecognizer(supported_language=language),  # validates 11-proef
        CaseNumberRecognizer(supported_language=language),  # format only, no checksum
    ]
