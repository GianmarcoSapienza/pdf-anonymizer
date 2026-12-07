"""Load the evaluation datasets into one common format.

Every dataset becomes a list of Example: a text plus the "gold" spans,
i.e. where the PII really is according to human annotators. metrics.py
compares these gold spans with what analyzer.py finds.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TAB_DIR = PROJECT_ROOT / "data" / "raw" / "tab"

# dev is for tuning and trying things; test only for the final numbers.
# (train exists too, but we train nothing, so it is never needed.)
TAB_FILES = {"dev": "echr_dev.json", "test": "echr_test.json"}

# TAB marks every mention as DIRECT, QUASI or NO_MASK. Only the first two
# must be hidden: "Republic of Turkey" is annotated but is not personal data.
TAB_TYPES_TO_MASK = ("DIRECT", "QUASI")

AI4PRIVACY_REPO = "ai4privacy/pii-masking-300k"
# We use the validation files only: we train nothing, and one language file
# is ~27 MB instead of ~800 MB for the whole dataset.
# ("openpiii" in the Italian name is a typo in the original dataset.)
AI4PRIVACY_FILES = {
    "en": "data/validation/1english_openpii_8k.jsonl",
    "it": "data/validation/italian_openpiii_8k.jsonl",
    "nl": "data/validation/dutch_openpii_7k.jsonl",
}

# Fixed seed: the same "random" 500 examples every run, so spaCy and GLiNER
# are always compared on exactly the same texts.
SAMPLE_SEED = 42


@dataclass(frozen=True)
class GoldSpan:
    """One piece of text that a human marked as PII."""

    start: int
    end: int
    label: str  # the dataset's own label, e.g. "PERSON" (TAB) or "EMAIL" (ai4privacy)
    # TAB only: who annotated it, and whether it is a DIRECT or QUASI identifier.
    # Keeping one span per annotator follows TAB's official evaluation:
    # recall is averaged over annotators, so no "merge" decision is needed.
    annotator: str | None = None
    identifier_type: str | None = None


@dataclass(frozen=True)
class Example:
    """A text and the PII it really contains."""

    example_id: str
    text: str
    spans: list[GoldSpan]


def load_tab(split: str = "dev", limit: int | None = None) -> list[Example]:
    """Load TAB court cases (one Example per document)."""
    if split not in TAB_FILES:
        raise ValueError(f"Unknown TAB split: {split!r}. Use one of {list(TAB_FILES)}")

    with open(TAB_DIR / TAB_FILES[split], encoding="utf-8") as file:
        documents = json.load(file)

    examples = []
    for document in documents[:limit]:
        spans = []
        for annotator, annotation in document["annotations"].items():
            for mention in annotation["entity_mentions"]:
                if mention["identifier_type"] not in TAB_TYPES_TO_MASK:
                    continue
                spans.append(
                    GoldSpan(
                        start=mention["start_offset"],
                        end=mention["end_offset"],
                        label=mention["entity_type"],
                        annotator=annotator,
                        identifier_type=mention["identifier_type"],
                    )
                )
        examples.append(
            Example(example_id=document["doc_id"], text=document["text"], spans=spans)
        )
    return examples


def load_ai4privacy(language: str = "en", limit: int | None = 500) -> list[Example]:
    """Load a fixed random sample of ai4privacy texts in one language.

    The first call downloads the language file (~27 MB) into the
    Hugging Face cache; later calls read it from disk.
    """
    if language not in AI4PRIVACY_FILES:
        raise ValueError(
            f"Unknown language: {language!r}. Use one of {list(AI4PRIVACY_FILES)}"
        )

    dataset = load_dataset(
        AI4PRIVACY_REPO, data_files=AI4PRIVACY_FILES[language], split="train"
    )
    # Shuffle before taking the first `limit` rows: the file may be ordered
    # by source or topic, and a sample from the top would not be representative.
    dataset = dataset.shuffle(seed=SAMPLE_SEED)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    return [
        Example(
            example_id=row["id"],
            text=row["source_text"],
            spans=[
                GoldSpan(start=mask["start"], end=mask["end"], label=mask["label"])
                for mask in row["privacy_mask"]
            ],
        )
        for row in dataset
    ]
