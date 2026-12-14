"""Tests for app.py: the function behind the page, without opening a browser."""

from pathlib import Path

import gradio as gr
import pymupdf
import pytest

from app import anonymize_upload, build_page


def test_upload_is_anonymized_and_deleted(tmp_path: Path) -> None:
    pdf = tmp_path / "letter.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Please write to john.miller@example.com")
        document.save(pdf)

    cleared, summary, text, output = anonymize_upload(str(pdf), "spacy")

    assert cleared is None
    assert "EMAIL_ADDRESS: 1" in summary
    assert "john.miller" not in text
    assert Path(output).name == "letter.anonymized.txt"
    assert Path(output).read_text(encoding="utf-8") == text
    # The uploaded copy contains the original personal data.
    assert not pdf.exists()


def test_broken_pdf_shows_error_and_is_deleted(tmp_path: Path) -> None:
    pdf = tmp_path / "broken.pdf"
    pdf.write_text("this is not a PDF")

    with pytest.raises(gr.Error):
        anonymize_upload(str(pdf), "spacy")

    assert not pdf.exists()


def test_page_can_be_built() -> None:
    assert isinstance(build_page(), gr.Blocks)
