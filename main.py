"""Anonymize a PDF: python main.py path/to/file.pdf [--backend gliner|spacy]

Pipeline, one page at a time:
    PDF -> pdf_extractor (digital text) or ocr (scanned page)
        -> analyzer (find PII spans) -> anonymizer (replace them) -> .txt file
"""

import os

# Must be set BEFORE importing the analyzer: the Hugging Face library reads it
# at import time. Without it, loading GLiNER contacts huggingface.co to check
# for model updates. No document text is sent, but a tool that promises
# "nothing leaves your machine" should not touch the network at all.
# (scripts/download_models.py does not set it: downloading needs the network.)
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse  # noqa: E402  (imports after the line above on purpose)
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from src.analyzer import BACKENDS, PiiAnalyzer  # noqa: E402
from src.anonymizer import anonymize  # noqa: E402
from src.ocr import OcrEngine  # noqa: E402
from src.pdf_extractor import extract_pages  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
# Outputs go to data/results/, never next to the input: inputs may live in
# data/raw/, which is read-only.
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "results"


def run(pdf_path: Path, output_path: Path, backend: str = "gliner") -> None:
    """Anonymize every page of a PDF and write the result as a text file."""
    start = time.perf_counter()

    # Step 1: read the digital text of every page (fast, no model needed).
    pages = extract_pages(pdf_path)
    print(f"Read {len(pages)} page(s) from {pdf_path.name}")

    # Load the models once, before the loop, and reuse them for every page.
    # The OCR model is loaded only if at least one page is a scan.
    analyzer = PiiAnalyzer(backend=backend)
    ocr_engine = OcrEngine() if any(page.needs_ocr for page in pages) else None

    anonymized_pages = []
    entity_counts: Counter[str] = Counter()
    for page in pages:
        # Step 2: scanned pages have no text layer, so we read them with OCR.
        if page.needs_ocr:
            text = ocr_engine.read_page(pdf_path, page.page_number)
            source = "OCR"
        else:
            text = page.text
            source = "text layer"

        # Step 3: find the PII spans (rules + NER model).
        results = analyzer.analyze(text)

        # Step 4: replace each span with its type, e.g. <PERSON>.
        anonymized = anonymize(text, results)
        anonymized_pages.append(anonymized.text)

        # We count what was actually replaced (duplicates already removed)
        # and print only counts and types, never the PII itself:
        # a log full of names and IBANs would be a data leak of its own.
        entity_counts.update(anonymized.replaced_types)
        print(
            f"  page {page.page_number} ({source}): "
            f"{len(anonymized.replaced_types)} PII replaced"
        )

    # Step 5: write all pages to one text file, with a visible page separator.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(
            f"===== Page {number} =====\n{text}"
            for number, text in enumerate(anonymized_pages, start=1)
        ),
        encoding="utf-8",
    )

    elapsed = time.perf_counter() - start
    print(f"PII replaced by type: {dict(entity_counts.most_common())}")
    print(f"Done in {elapsed:.1f}s ({elapsed / len(pages):.2f}s per page, models included)")
    print(f"Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonymize a PDF locally, on CPU.")
    parser.add_argument("pdf", type=Path, help="PDF file to anonymize")
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        # GLiNER is the default because it misses fewer DIRECT identifiers
        # (TAB dev recall 0.986 vs 0.956) and has higher recall on both
        # datasets. spaCy is ~25x faster and hides less harmless text.
        default="gliner",
        help="NER model used next to the rules (default: gliner)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="output .txt file (default: data/results/<pdf name>.anonymized.txt)",
    )
    args = parser.parse_args()

    output_path = args.output or DEFAULT_OUTPUT_DIR / f"{args.pdf.stem}.anonymized.txt"
    run(args.pdf, output_path, backend=args.backend)


if __name__ == "__main__":
    main()
