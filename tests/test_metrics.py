"""Tests for src/metrics.py, on tiny hand-made examples with known answers."""

import pytest
from presidio_analyzer import RecognizerResult

from src.dataset_loaders import Example, GoldSpan
from src.metrics import evaluate, f_beta, merge_predictions, required_offsets

TEXT = "Mr Cengiz Polat lives in Istanbul."
#       0123456789012345678901234567890123
NAME = GoldSpan(0, 15, "PERSON")  # "Mr Cengiz Polat"
CITY = GoldSpan(25, 33, "LOC")  # "Istanbul"


def found(start: int, end: int, entity_type: str = "X") -> RecognizerResult:
    return RecognizerResult(entity_type, start, end, 1.0)


def test_title_and_spaces_are_not_required() -> None:
    # Only "Cengiz" and "Polat" must be hidden, not "Mr" nor the spaces.
    required = required_offsets(TEXT, NAME)

    assert required == set(range(3, 9)) | set(range(10, 15))


def test_name_without_title_counts_as_hidden() -> None:
    example = Example("1", TEXT, [NAME])

    scores = evaluate([example], [[found(3, 15)]])  # "Cengiz Polat"

    assert scores.recall == 1.0


def test_half_name_counts_as_missed() -> None:
    example = Example("1", TEXT, [NAME])

    scores = evaluate([example], [[found(3, 9)]])  # only "Cengiz"

    assert scores.recall == 0.0


def test_label_does_not_matter() -> None:
    # A city found as ORGANIZATION is still hidden: label-agnostic metric.
    example = Example("1", TEXT, [CITY])

    scores = evaluate([example], [[found(25, 33, "ORGANIZATION")]])

    assert scores.recall == 1.0


def test_precision_counts_false_positives() -> None:
    # Two hidden regions: one is the city, one ("lives") is not PII.
    example = Example("1", TEXT, [CITY])

    scores = evaluate([example], [[found(25, 33), found(16, 21)]])

    assert scores.predicted_total == 2
    assert scores.predicted_correct == 1
    assert scores.precision == 0.5


def test_overlapping_predictions_count_once() -> None:
    # Email + URL inside it: one hidden region, not two predictions.
    assert merge_predictions([found(5, 28), found(5, 13), found(17, 28)]) == [(5, 28)]


def test_each_annotator_counts_separately() -> None:
    # Same name marked by two annotators, city by one: 3 gold spans.
    spans = [
        GoldSpan(0, 15, "PERSON", annotator="a1"),
        GoldSpan(0, 15, "PERSON", annotator="a2"),
        GoldSpan(25, 33, "LOC", annotator="a2"),
    ]
    example = Example("1", TEXT, spans)

    scores = evaluate([example], [[found(3, 15)]])  # only the name is hidden

    assert scores.gold_total == 3
    assert scores.gold_hidden == 2
    assert scores.recall == pytest.approx(2 / 3)


def test_recall_by_label() -> None:
    example = Example("1", TEXT, [NAME, CITY])

    scores = evaluate([example], [[found(3, 15)]])

    assert scores.recall_by_label == {"LOC": 0.0, "PERSON": 1.0}


def test_direct_and_quasi_recall_are_separate() -> None:
    spans = [
        GoldSpan(0, 15, "PERSON", identifier_type="DIRECT"),
        GoldSpan(25, 33, "LOC", identifier_type="QUASI"),
    ]

    scores = evaluate([Example("1", TEXT, spans)], [[found(3, 15)]])

    assert scores.recall_by_identifier == {"DIRECT": 1.0, "QUASI": 0.0}


def test_no_identifier_recall_without_identifier_types() -> None:
    # ai4privacy does not distinguish DIRECT from QUASI.
    scores = evaluate([Example("1", TEXT, [NAME])], [[found(3, 15)]])

    assert scores.recall_by_identifier == {}


def test_f_beta() -> None:
    assert f_beta(0.5, 0.5, beta=1) == pytest.approx(0.5)
    # F2 weighs recall more: high recall, low precision scores better than F1.
    assert f_beta(0.25, 1.0, beta=2) > f_beta(0.25, 1.0, beta=1)
    assert f_beta(0.0, 0.0, beta=2) == 0.0


def test_no_predictions() -> None:
    scores = evaluate([Example("1", TEXT, [NAME])], [[]])

    assert scores.recall == 0.0
    assert scores.precision == 0.0
    assert scores.f2 == 0.0


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        evaluate([Example("1", TEXT, [NAME])], [])
