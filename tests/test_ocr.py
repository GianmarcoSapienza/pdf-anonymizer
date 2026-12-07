"""Tests for src/ocr.py.

These tests need the OCR model in models/ocr/. If it has not been
downloaded yet, they are skipped instead of failing, with a clear message. This is needed because the standard model of RapidOCR is done for the chinese language. The "Latin" model looked the most accurate for European languages.
All PII below is fake.
"""

from pathlib import Path

import pymupdf
import pytest

from src.ocr import DEFAULT_MODEL_DIR, REC_MODEL_FILE, OcrEngine

pytestmark = pytest.mark.skipif(
    not (DEFAULT_MODEL_DIR / REC_MODEL_FILE).is_file(),
    reason="OCR model missing: run python scripts/download_models.py",
)

ENGLISH_LINES = [
    "Customer: John Miller",
    "Email: john.miller@example.com",
    "IBAN: GB82 WEST 1234 5698 7654 32",
]

ITALIAN_LINES = [
    "Cliente: Mario Rossi",
    "Codice Fiscale: RSSMRA85T10A562S",
    "IBAN: IT60 X054 2811 1010 0000 0123 456",
    "Nota: il pagamento è dovuto entro venerdì, perché la città è chiusa.",
]


def build_scanned_pdf(path: Path, lines: list[str]) -> Path:
    """Write a PDF whose only page is a picture of the given lines (no text layer)."""
    document = pymupdf.open()
    text_page = document.new_page()
    for line_number, line in enumerate(lines):
        text_page.insert_text((72, 72 + line_number * 20), line, fontsize=11)
    pixmap = text_page.get_pixmap(dpi=150)
    # Replace the text page with its picture, like a scanner would.
    document.delete_page(0)
    scan_page = document.new_page()
    scan_page.insert_image(scan_page.rect, pixmap=pixmap)
    document.save(path)
    document.close()
    return path


# scope="module": the model is loaded once for all tests in this file,
# which is also how the real pipeline uses OcrEngine.
@pytest.fixture(scope="module")
def engine() -> OcrEngine:
    return OcrEngine()


def test_scanned_page_has_no_text_layer(tmp_path: Path) -> None:
    # Sanity check: the test PDF really needs OCR, otherwise the
    # other tests would not prove anything.
    pdf = build_scanned_pdf(tmp_path / "scan.pdf", ENGLISH_LINES)
    with pymupdf.open(pdf) as document:
        assert document[0].get_text().strip() == ""


def test_reads_english_scan_with_spaces(engine: OcrEngine, tmp_path: Path) -> None:
    pdf = build_scanned_pdf(tmp_path / "scan_en.pdf", ENGLISH_LINES)

    text = engine.read_page(pdf, 1)

    # Spaces matter: "JohnMiller" would not be recognised as a person.
    for line in ENGLISH_LINES:
        assert line in text


def test_reads_italian_scan_with_accents(engine: OcrEngine, tmp_path: Path) -> None:
    pdf = build_scanned_pdf(tmp_path / "scan_it.pdf", ITALIAN_LINES)

    text = engine.read_page(pdf, 1)

    for line in ITALIAN_LINES:
        assert line in text


def test_blank_page_returns_empty_string(engine: OcrEngine, tmp_path: Path) -> None:
    pdf = tmp_path / "blank.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(pdf)
    document.close()

    assert engine.read_page(pdf, 1) == ""


def test_invalid_page_number_raises(engine: OcrEngine, tmp_path: Path) -> None:
    pdf = build_scanned_pdf(tmp_path / "scan.pdf", ENGLISH_LINES)

    with pytest.raises(ValueError):
        engine.read_page(pdf, 2)
    with pytest.raises(ValueError):
        engine.read_page(pdf, 0)


def test_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OcrEngine(model_dir=tmp_path)
