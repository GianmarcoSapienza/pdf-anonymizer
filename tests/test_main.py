"""End-to-end test for main.py: a whole PDF goes in, an anonymized .txt comes out.

Uses the spaCy backend because it loads in ~1 s; GLiNER is covered in
test_analyzer.py. Needs the OCR model, because page 2 is a scan.
All PII below is fake.
"""

from pathlib import Path

import pymupdf
import pytest

from main import run
from src.ocr import DEFAULT_MODEL_DIR, REC_MODEL_FILE

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / REC_MODEL_FILE).is_file(),
    reason="OCR model missing: run python scripts/download_models.py",
)

DIGITAL_LINES = ["Customer: John Miller", "IBAN: GB82 WEST 1234 5698 7654 32"]
SCANNED_LINES = ["Email: mario.rossi@example.com", "IBAN: IT60 X054 2811 1010 0000 0123 456"]


def build_two_page_pdf(path: Path) -> Path:
    """Page 1 with a text layer, page 2 as a picture only (a scan)."""
    document = pymupdf.open()
    page = document.new_page()
    for line_number, line in enumerate(DIGITAL_LINES):
        page.insert_text((72, 72 + line_number * 20), line, fontsize=11)

    temp = document.new_page()
    for line_number, line in enumerate(SCANNED_LINES):
        temp.insert_text((72, 72 + line_number * 20), line, fontsize=11)
    pixmap = temp.get_pixmap(dpi=150)
    document.delete_page(1)
    scan = document.new_page()
    scan.insert_image(scan.rect, pixmap=pixmap)

    document.save(path)
    document.close()
    return path


@pytest.fixture(scope="module")
def output_text(tmp_path_factory: pytest.TempPathFactory) -> str:
    # The pipeline runs once; every test below inspects the same output file.
    folder = tmp_path_factory.mktemp("main")
    pdf = build_two_page_pdf(folder / "input.pdf")
    output = folder / "output.txt"
    run(pdf, output, backend="spacy")
    return output.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "pii",
    [
        "John Miller",
        "GB82 WEST 1234 5698 7654 32",
        "mario.rossi@example.com",  # only reachable through OCR
        "IT60 X054 2811 1010 0000 0123 456",  # only reachable through OCR
    ],
)
def test_no_pii_left_in_output(output_text: str, pii: str) -> None:
    assert pii not in output_text


def test_both_pages_written_in_order(output_text: str) -> None:
    assert output_text.index("===== Page 1 =====") < output_text.index("===== Page 2 =====")


def test_scanned_page_was_read_and_anonymized(output_text: str) -> None:
    # If OCR had been skipped, page 2 would be empty and the test above
    # would pass for the wrong reason.
    page_2 = output_text.split("===== Page 2 =====")[1]

    assert "<EMAIL_ADDRESS>" in page_2
    assert "<IBAN_CODE>" in page_2
