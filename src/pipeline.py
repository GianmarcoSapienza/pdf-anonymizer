"""The whole pipeline in one place: PDF in, anonymized pages out.

main.py (terminal) and app.py (web page) both use this module, so the two
ways of using the project can never give different results.
"""

from dataclasses import dataclass
from pathlib import Path

from src.analyzer import Backend, PiiAnalyzer
from src.anonymizer import anonymize
from src.ocr import OcrEngine
from src.pdf_extractor import extract_pages


@dataclass(frozen=True)
class AnonymizedPage:
    """One page after anonymization."""

    page_number: int
    source: str  # "text layer" or "OCR": where the text came from
    text: str
    replaced_types: list[str]


class PdfAnonymizer:
    """Load the models once and anonymize any number of PDFs."""

    def __init__(self, backend: Backend = "gliner"):
        self._analyzer = PiiAnalyzer(backend=backend)
        # Loaded only when the first scanned page arrives: many PDFs have none.
        self._ocr_engine: OcrEngine | None = None

    def anonymize_pdf(self, pdf_path: str | Path) -> list[AnonymizedPage]:
        """Read every page, find the PII and replace it with its type."""
        pages = []
        for page in extract_pages(pdf_path):
            # Scanned pages have no text layer, so we read them with OCR.
            if page.needs_ocr:
                if self._ocr_engine is None:
                    self._ocr_engine = OcrEngine()
                text = self._ocr_engine.read_page(pdf_path, page.page_number)
                source = "OCR"
            else:
                text = page.text
                source = "text layer"

            anonymized = anonymize(text, self._analyzer.analyze(text))
            pages.append(
                AnonymizedPage(
                    page_number=page.page_number,
                    source=source,
                    text=anonymized.text,
                    replaced_types=anonymized.replaced_types,
                )
            )
        return pages


def join_pages(pages: list[AnonymizedPage]) -> str:
    """Put all pages in one text, with a visible separator before each."""
    return "\n".join(f"===== Page {page.page_number} =====\n{page.text}" for page in pages)
