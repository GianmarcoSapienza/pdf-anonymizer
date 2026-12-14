"""Tests for src/pipeline.py. The full run on a scanned page is in test_main.py."""

from pathlib import Path

import pymupdf
import pytest

from src.pipeline import AnonymizedPage, PdfAnonymizer, join_pages


@pytest.fixture(scope="module")
def anonymizer() -> PdfAnonymizer:
    return PdfAnonymizer(backend="spacy")


def test_digital_page(anonymizer: PdfAnonymizer, tmp_path: Path) -> None:
    path = tmp_path / "input.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Please write to john.miller@example.com")
        document.save(path)

    pages = anonymizer.anonymize_pdf(path)

    assert len(pages) == 1
    assert pages[0].source == "text layer"
    assert pages[0].replaced_types == ["EMAIL_ADDRESS"]
    assert "john.miller" not in pages[0].text


def test_missing_pdf_raises(anonymizer: PdfAnonymizer) -> None:
    with pytest.raises(FileNotFoundError):
        anonymizer.anonymize_pdf("missing.pdf")


def test_join_pages_keeps_order_and_numbers() -> None:
    pages = [AnonymizedPage(1, "OCR", "first", []), AnonymizedPage(2, "OCR", "second", [])]

    assert join_pages(pages) == "===== Page 1 =====\nfirst\n===== Page 2 =====\nsecond"
