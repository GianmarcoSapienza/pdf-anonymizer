"""Extract text from PDF pages with PyMuPDF.

This module only reads digital text layers. Pages without enough text
(scans, photos) are flagged with `needs_ocr` so that ocr.py can handle them
later: keeping the two steps separate lets us measure their cost independently.
"""

from dataclasses import dataclass
from pathlib import Path

import pymupdf

# Below this many non-whitespace characters we treat a page as "no text layer".
# A scanned page often still contains a few stray characters (page numbers,
# watermarks added by the scanner), so checking for an empty string is not enough.
DEFAULT_MIN_CHARS = 20


@dataclass(frozen=True)
class PageText:
    """Text extracted from a single PDF page."""

    page_number: int  # 1-based, to match what a human sees in a PDF viewer
    text: str
    needs_ocr: bool
    #actually hints of the types that the class should contain, not mandatory for python
    


def needs_ocr(text: str, min_chars: int = DEFAULT_MIN_CHARS) -> bool:
    """Return True if the text is too short to be a real text layer."""
    # Count only visible characters: a page made of spaces and newlines is empty.
    visible_chars = sum(1 for char in text if not char.isspace())
    return visible_chars < min_chars


def extract_pages(
    pdf_path: str | Path, min_chars: int = DEFAULT_MIN_CHARS
) -> list[PageText]:
    """Extract the text of every page of a PDF.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is not a valid PDF or is password protected.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        # filetype="pdf" forces PDF parsing: without it PyMuPDF would happily
        # open a .txt or an image as a "document", hiding a wrong input.
        document = pymupdf.open(path, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as error:
        raise ValueError(f"Not a valid PDF: {path}") from error

    with document:
        if document.needs_pass:
            raise ValueError(f"PDF is password protected: {path}")

        pages = []
        for index, page in enumerate(document):
            # sort=True returns blocks in natural reading order (top-left to
            # bottom-right) instead of the order they were written in the file.
            # This matters for PII detection: a name split across two blocks
            # written out of order would never be recognised as one entity.
            text = page.get_text("text", sort=True)
            pages.append(
                PageText(
                    page_number=index + 1,
                    text=text,
                    needs_ocr=needs_ocr(text, min_chars),
                )
            )
    return pages
