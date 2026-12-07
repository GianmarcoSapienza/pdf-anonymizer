"""Tests for src/dataset_loaders.py.

TAB tests need data/raw/tab/ (git-ignored, downloaded by hand).
ai4privacy tests need the English file in the Hugging Face cache
(the first run of experiments/run_benchmark.py downloads it).
Missing data -> tests are skipped, not failed.
"""

import json

import pytest
from huggingface_hub import try_to_load_from_cache

from src.dataset_loaders import (
    AI4PRIVACY_FILES,
    AI4PRIVACY_REPO,
    TAB_DIR,
    TAB_FILES,
    load_ai4privacy,
    load_tab,
)

tab_missing = not (TAB_DIR / TAB_FILES["dev"]).is_file()
ai4privacy_missing = (
    try_to_load_from_cache(AI4PRIVACY_REPO, AI4PRIVACY_FILES["en"], repo_type="dataset")
    is None
)


def test_unknown_tab_split_raises() -> None:
    with pytest.raises(ValueError):
        load_tab(split="train")


def test_unknown_language_raises() -> None:
    with pytest.raises(ValueError):
        load_ai4privacy(language="fr")


@pytest.mark.skipif(tab_missing, reason="TAB data missing in data/raw/tab/")
class TestTab:
    def test_limit(self) -> None:
        assert len(load_tab(split="dev", limit=3)) == 3

    def test_only_spans_to_mask(self) -> None:
        # Count DIRECT + QUASI mentions straight from the raw file and compare:
        # NO_MASK mentions must be dropped, all the others kept.
        with open(TAB_DIR / TAB_FILES["dev"], encoding="utf-8") as file:
            raw = json.load(file)[0]
        expected = sum(
            mention["identifier_type"] in ("DIRECT", "QUASI")
            for annotation in raw["annotations"].values()
            for mention in annotation["entity_mentions"]
        )

        example = load_tab(split="dev", limit=1)[0]

        assert len(example.spans) == expected
        assert {span.identifier_type for span in example.spans} <= {"DIRECT", "QUASI"}

    def test_spans_keep_their_annotator(self) -> None:
        example = load_tab(split="dev", limit=1)[0]

        # The first dev document has two annotators: both must be kept.
        assert {span.annotator for span in example.spans} == {"annotator1", "annotator10"}

    def test_spans_point_inside_the_text(self) -> None:
        for example in load_tab(split="dev", limit=10):
            for span in example.spans:
                assert 0 <= span.start < span.end <= len(example.text)


@pytest.mark.skipif(ai4privacy_missing, reason="ai4privacy file not downloaded yet")
class TestAi4privacy:
    def test_limit(self) -> None:
        assert len(load_ai4privacy(limit=5)) == 5

    def test_sample_is_always_the_same(self) -> None:
        # Fixed seed: spaCy and GLiNER must see exactly the same texts.
        first = [example.example_id for example in load_ai4privacy(limit=20)]
        second = [example.example_id for example in load_ai4privacy(limit=20)]

        assert first == second

    def test_spans_match_the_text(self) -> None:
        for example in load_ai4privacy(limit=50):
            for span in example.spans:
                assert 0 <= span.start < span.end <= len(example.text)
                assert span.annotator is None
