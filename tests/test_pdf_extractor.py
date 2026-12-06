"""Tests for src/pdf_extractor.py.

The test PDF is generated on the fly instead of being committed: *.pdf is
git-ignored because real PDFs may contain personal data. All PII below is
fake (example IBAN from the IBAN standard, reserved example.com domain,
Ofcom drama phone range).
"""

from pathlib import Path

import pymupdf
import pytest

from src.pdf_extractor import PageText, extract_pages, needs_ocr

SAMPLE_LINES = [
    "INVOICE 2026-001",
    "Customer: John Miller",
    "Address: 221B Baker Street, London NW1 6XE",
    "Email: john.miller@example.com",
    "Phone: +44 20 7946 0958",
    "IBAN: GB82 WEST 1234 5698 7654 32",
]


def build_sample_pdf(path: Path) -> Path:
    """Write a 3-page PDF: digital text, scanned image, blank page."""
    document = pymupdf.open()

    # Page 1: a normal digital page with a real text layer.
    text_page = document.new_page()
    for line_number, line in enumerate(SAMPLE_LINES):
        text_page.insert_text((72, 72 + line_number * 20), line, fontsize=11)

    # Page 2: the same content as a picture only, to simulate a scanned page.
    # It looks identical to a human but has no text layer, so it needs OCR.
    pixmap = text_page.get_pixmap(dpi=150)
    scan_page = document.new_page()
    scan_page.insert_image(scan_page.rect, pixmap=pixmap)

    # Page 3: completely blank.
    document.new_page()

    document.save(path)
    document.close()
    return path


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    # tmp_path is a temporary folder created and deleted by pytest,
    # so the test never leaves PDFs with (fake) PII around the project.
    return build_sample_pdf(tmp_path / "sample_invoice.pdf")


def test_extracts_one_entry_per_page(sample_pdf: Path) -> None:
    pages = extract_pages(sample_pdf)

    assert len(pages) == 3
    assert all(isinstance(page, PageText) for page in pages)
    assert [page.page_number for page in pages] == [1, 2, 3]


def test_digital_page_keeps_pii_intact(sample_pdf: Path) -> None:
    text = extract_pages(sample_pdf)[0].text

    # Each PII value must survive extraction as one unbroken string,
    # otherwise the recognizers downstream cannot match it.
    for expected in [
        "John Miller",
        "john.miller@example.com",
        "+44 20 7946 0958",
        "GB82 WEST 1234 5698 7654 32",
    ]:
        assert expected in text


def test_digital_page_keeps_reading_order(sample_pdf: Path) -> None:
    text = extract_pages(sample_pdf)[0].text

    assert text.index("Customer") < text.index("Email") < text.index("IBAN")


def test_ocr_flags(sample_pdf: Path) -> None:
    pages = extract_pages(sample_pdf)

    assert pages[0].needs_ocr is False
    assert pages[1].needs_ocr is True  # scanned image
    assert pages[2].needs_ocr is True  # blank page


def test_needs_ocr_ignores_whitespace() -> None:
    assert needs_ocr("   \n\n\t  ", min_chars=1) is True
    assert needs_ocr("12", min_chars=20) is True
    assert needs_ocr("a" * 20, min_chars=20) is False


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_pages(tmp_path / "missing.pdf")


def test_non_pdf_file_raises(tmp_path: Path) -> None:
    fake_pdf = tmp_path / "notes.pdf"
    fake_pdf.write_text("this is not a pdf")

    with pytest.raises(ValueError):
        extract_pages(fake_pdf)


def test_password_protected_pdf_raises(tmp_path: Path) -> None:
    path = tmp_path / "locked.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "secret")
    document.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="user",
        owner_pw="owner",
    )
    document.close()

    with pytest.raises(ValueError):
        extract_pages(path)
