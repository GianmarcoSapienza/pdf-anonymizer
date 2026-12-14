"""Compare gold spans (humans) with predicted spans (analyzer).

The main question is label-agnostic: "was this PII hidden, yes or no?".
For privacy it does not matter if a name is called PERSON or ORGANIZATION,
only that its characters disappear.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from presidio_analyzer import RecognizerResult

from src.dataset_loaders import Example, GoldSpan

# Words that do not need hiding for a gold span to count as hidden: hiding
# "Mr" or "Tel" protects nobody. Based on TAB's official evaluation script
# (titles + "no"/"nr"), plus common determiners/prepositions it skips via
# spaCy and a few field words. Extend this set if error analysis shows more.
IGNORED_WORDS = {
    "mr", "mrs", "ms", "dr", "no", "nr", "about",
    "the", "a", "an", "of", "in", "on", "at", "and",
    "tel", "phone",
}
# Same characters as TAB's evaluation: spaces and punctuation around a PII.
IGNORED_CHARACTERS = set(" ,.-;:/&()[]–'\" ’“”")

WORD_PATTERN = re.compile(r"\w+")


@dataclass(frozen=True)
class Scores:
    """Benchmark results for one dataset and one backend."""

    gold_total: int
    gold_hidden: int
    predicted_total: int
    predicted_correct: int
    precision: float
    recall: float
    f1: float
    f2: float
    recall_by_label: dict[str, float]
    # TAB only: recall for DIRECT and QUASI identifiers (empty for ai4privacy).
    recall_by_identifier: dict[str, float]


def required_offsets(text: str, span: GoldSpan) -> set[int]:
    """Character positions of a gold span that really must be hidden."""
    required = {
        offset
        for offset in range(span.start, span.end)
        if text[offset] not in IGNORED_CHARACTERS
    }
    for word in WORD_PATTERN.finditer(text, span.start, span.end):
        if word.group().lower() in IGNORED_WORDS:
            required -= set(range(word.start(), word.end()))
    return required


def merge_predictions(predictions: list[RecognizerResult]) -> list[tuple[int, int]]:
    """Merge overlapping predicted spans into the regions that get hidden.

    The analyzer can return overlapping spans (an email and a URL inside it).
    The anonymizer hides their union, so we score that union: one hidden
    region counts once, not once per recognizer that found it.
    """
    regions: list[tuple[int, int]] = []
    for result in sorted(predictions, key=lambda r: r.start):
        if regions and result.start < regions[-1][1]:
            last_start, last_end = regions[-1]
            regions[-1] = (last_start, max(last_end, result.end))
        else:
            regions.append((result.start, result.end))
    return regions


def f_beta(precision: float, recall: float, beta: float) -> float:
    """F-score: beta=1 weighs P and R equally, beta=2 weighs recall twice."""
    if precision == 0 and recall == 0:
        return 0.0
    return (1 + beta**2) * precision * recall / (beta**2 * precision + recall)


def recall_per_group(counts: dict[str, list[int]]) -> dict[str, float]:
    """Turn {group: [hidden, total]} into {group: recall}, sorted by name."""
    return {group: hidden / total for group, (hidden, total) in sorted(counts.items())}


def evaluate(
    examples: list[Example], predictions: list[list[RecognizerResult]]
) -> Scores:
    """Score predictions against gold spans, micro-averaged over all spans.

    `predictions[i]` must be the analyzer output for `examples[i].text`.
    TAB has one span per annotator, so a PII marked by two annotators
    counts twice: this is the micro-average over annotators of TAB's
    official evaluation.
    """
    if len(examples) != len(predictions):
        raise ValueError("examples and predictions must have the same length")

    gold_total = gold_hidden = predicted_total = predicted_correct = 0
    hidden_by_label: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    # A DIRECT identifier (a full name) reveals the person on its own; a QUASI
    # one (a date, a city) only in combination. One average would hide which
    # of the two we miss, so they are also counted separately.
    hidden_by_identifier: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for example, found in zip(examples, predictions):
        regions = merge_predictions(found)
        masked = {offset for start, end in regions for offset in range(start, end)}

        # Recall side: is every gold span fully hidden?
        for span in example.spans:
            hidden = required_offsets(example.text, span) <= masked
            gold_total += 1
            gold_hidden += hidden
            hidden_by_label[span.label][0] += hidden
            hidden_by_label[span.label][1] += 1
            if span.identifier_type is not None:
                hidden_by_identifier[span.identifier_type][0] += hidden
                hidden_by_identifier[span.identifier_type][1] += 1

        # Precision side: does every hidden region touch some gold span?
        for start, end in regions:
            predicted_total += 1
            predicted_correct += any(
                start < span.end and end > span.start for span in example.spans
            )

    recall = gold_hidden / gold_total if gold_total else 0.0
    precision = predicted_correct / predicted_total if predicted_total else 0.0
    return Scores(
        gold_total=gold_total,
        gold_hidden=gold_hidden,
        predicted_total=predicted_total,
        predicted_correct=predicted_correct,
        precision=precision,
        recall=recall,
        f1=f_beta(precision, recall, beta=1),
        f2=f_beta(precision, recall, beta=2),
        recall_by_label=recall_per_group(hidden_by_label),
        recall_by_identifier=recall_per_group(hidden_by_identifier),
    )
