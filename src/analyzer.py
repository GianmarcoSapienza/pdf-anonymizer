"""Find PII in text: rule-based recognizers + one NER model (spaCy or GLiNER).

The backend parameter is the only difference between the two experiments:
the rules come from recognizers.py in both cases, so the comparison
measures the NER model alone.
"""

from typing import Literal

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry, RecognizerResult
from presidio_analyzer.nlp_engine import SpacyNlpEngine
from presidio_analyzer.predefined_recognizers import GLiNERRecognizer, SpacyRecognizer

from src.recognizers import build_recognizers

Backend = Literal["spacy", "gliner"]
BACKENDS = ("spacy", "gliner")

# One spaCy model per language. Only English is installed for Phase 2;
# Italian and Dutch models will be added in Phase 4.
SPACY_MODELS = {"en": "en_core_web_lg"}

GLINER_MODEL = "urchade/gliner_multi_pii-v1"

# GLiNER is zero-shot: we tell it which labels to look for, in plain words.
# Each label is mapped to the same entity names spaCy produces in Presidio,
# so both backends output identical types and can be scored the same way.
# Several labels can map to one type: "address" catches street addresses
# that the generic "location" label tends to miss.
GLINER_LABELS = {
    "person": "PERSON",
    "organization": "ORGANIZATION",
    "location": "LOCATION",
    "address": "LOCATION",
    "date": "DATE_TIME",
    # Without its own label GLiNER ignores clock times ("10:30 AM"): the first
    # benchmark found only 3.7% of them, while spaCy finds them by default.
    "time": "DATE_TIME",
    "nationality": "NRP",
}


class ModelOnlyGLiNERRecognizer(GLiNERRecognizer):
    """GLiNER that searches only for the labels in GLINER_LABELS.

    By default Presidio also passes GLiNER every entity type of the rules
    (PHONE_NUMBER, IBAN_CODE, ...), so GLiNER would hunt for those too.
    spaCy never does that, so the experiment would no longer change a single
    variable, and GLiNER would be slower because of extra labels.
    """

    def analyze(self, text, entities, nlp_artifacts=None):
        own_entities = [entity for entity in entities if entity in self.supported_entities]
        return super().analyze(text, own_entities, nlp_artifacts)


class PiiAnalyzer:
    """Load the models once and find PII in any number of texts."""

    def __init__(self, backend: Backend = "spacy", language: str = "en"):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend: {backend!r}. Use one of {BACKENDS}")
        if language not in SPACY_MODELS:
            raise ValueError(
                f"No spaCy model configured for language {language!r}. "
                f"Available: {list(SPACY_MODELS)}"
            )
        self.backend = backend
        self.language = language

        # spaCy is loaded with both backends: Presidio needs it to split the
        # text into words and lemmas, which context words ("phone", "iban")
        # use to raise scores. With GLiNER, spaCy does no NER (see below).
        nlp_engine = SpacyNlpEngine(
            models=[{"lang_code": language, "model_name": SPACY_MODELS[language]}]
        )
        nlp_engine.load()

        # The registry is the list of recognizers the engine will run.
        # First the rules, identical for both backends...
        registry = RecognizerRegistry(supported_languages=[language])
        for recognizer in build_recognizers(language):
            registry.add_recognizer(recognizer)

        # ...then the single NER model: the one variable of the experiment.
        if backend == "spacy":
            registry.add_recognizer(SpacyRecognizer(supported_language=language))
        else:
            # Turn off spaCy's own NER: its results would be ignored anyway,
            # and running it would add its time to GLiNER's latency,
            # making the speed comparison unfair.
            nlp_engine.nlp[language].disable_pipe("ner")
            registry.add_recognizer(
                ModelOnlyGLiNERRecognizer(
                    supported_language=language,
                    model_name=GLINER_MODEL,
                    entity_mapping=GLINER_LABELS,
                    # Force CPU: the project's claim is about CPU latency,
                    # and on a Mac Presidio would otherwise pick the GPU (MPS).
                    map_location="cpu",
                )
            )

        self._engine = AnalyzerEngine(
            registry=registry,
            nlp_engine=nlp_engine,
            supported_languages=[language],
        )

    def analyze(self, text: str) -> list[RecognizerResult]:
        """Return every PII span found in the text, sorted by position."""
        # No score threshold: every candidate is returned. A missed PII is a
        # data breach, so filtering low scores is left to a later, measured step.
        results = self._engine.analyze(text=text, language=self.language)
        return sorted(results, key=lambda result: (result.start, result.end))
