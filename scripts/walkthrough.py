"""Show what happens to a PDF at every step of the pipeline.

    python scripts/walkthrough.py                 # uses a demo PDF with fake data
    python scripts/walkthrough.py my.pdf --backend spacy

A learning tool: unlike main.py it PRINTS THE PII it finds,
so use it only on demo PDFs with fake data, never on real documents.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # same reason as in main.py

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Running "python scripts/walkthrough.py" puts only scripts/ on Python's
# import path; adding the project root lets us import the src/ modules.
sys.path.insert(0, str(PROJECT_ROOT))

import pymupdf  # noqa: E402

from src.analyzer import BACKENDS, PiiAnalyzer  # noqa: E402
from src.anonymizer import anonymize  # noqa: E402
from src.ocr import OcrEngine  # noqa: E402
from src.pdf_extractor import extract_pages  # noqa: E402

DEMO_PDF = PROJECT_ROOT / "data" / "raw" / "synthetic_pdfs" / "demo_invoice.pdf"

# All fake: example IBANs from the IBAN standard, reserved example.com domain.
DEMO_DIGITAL_PAGE = [
    "INVOICE 2026-001",
    "Customer: John Miller",
    "Address: 221B Baker Street, London NW1 6XE",
    "Email: john.miller@example.com",
    "Phone: +44 20 7946 0958",
    "IBAN: GB82 WEST 1234 5698 7654 32",
]
DEMO_SCANNED_PAGE = [
    "Payment authorisation",
    "I, Mario Rossi, authorise Acme Corporation",
    "to charge IBAN IT60 X054 2811 1010 0000 0123 456.",
    "Signed in Rome on 3 November 2026.",
]


def create_demo_pdf(path: Path) -> None:
    """Page 1: digital text. Page 2: the same kind of content as a picture (a scan)."""
    document = pymupdf.open()
    page = document.new_page()
    for line_number, line in enumerate(DEMO_DIGITAL_PAGE):
        page.insert_text((72, 72 + line_number * 20), line, fontsize=11)

    # Draw the second page on a temporary page, photograph it, keep only the photo.
    temp = document.new_page()
    for line_number, line in enumerate(DEMO_SCANNED_PAGE):
        temp.insert_text((72, 72 + line_number * 20), line, fontsize=11)
    pixmap = temp.get_pixmap(dpi=150)
    document.delete_page(1)
    scan = document.new_page()
    scan.insert_image(scan.rect, pixmap=pixmap)

    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(path)
    document.close()


def title(text: str) -> None:
    print(f"\n{'=' * 70}\n{text}\n{'=' * 70}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path, nargs="?", default=DEMO_PDF)
    parser.add_argument("--backend", choices=BACKENDS, default="gliner")
    args = parser.parse_args()

    if args.pdf == DEMO_PDF and not DEMO_PDF.exists():
        create_demo_pdf(DEMO_PDF)
        print(f"Created demo PDF: {DEMO_PDF}")

    title(f"STEP 1 - pdf_extractor.extract_pages({args.pdf.name})")
    pages = extract_pages(args.pdf)
    for page in pages:
        print(f"\n{page!r}")

    print("\nLoading models (once, before the page loop)...")
    analyzer = PiiAnalyzer(backend=args.backend)
    ocr_engine = OcrEngine() if any(page.needs_ocr for page in pages) else None

    for page in pages:
        title(f"PAGE {page.page_number}")

        print("\nSTEP 2 - which text do we use?")
        if page.needs_ocr:
            text = ocr_engine.read_page(args.pdf, page.page_number)
            print("needs_ocr=True -> OcrEngine.read_page() returned:")
        else:
            text = page.text
            print("needs_ocr=False -> we keep page.text as it is:")
        print(f"{text!r}")

        print(f"\nSTEP 3 - PiiAnalyzer(backend={args.backend!r}).analyze(text) returned:")
        results = analyzer.analyze(text)
        for result in results:
            recognizer = result.recognition_metadata["recognizer_name"]
            print(
                f"  {result.entity_type:<15} start={result.start:<4} end={result.end:<4}"
                f" score={result.score:.2f}  {text[result.start:result.end]!r:<38} by {recognizer}"
            )

        anonymized = anonymize(text, results)
        print("\nSTEP 4 - anonymize(text, results) returned:")
        print(f"replaced_types={anonymized.replaced_types}")
        print(f"text:\n{anonymized.text}")


if __name__ == "__main__":
    main()
