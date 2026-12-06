"""Read text from scanned PDF pages with RapidOCR (CPU, fully local).

Used only for pages that pdf_extractor.py flags with `needs_ocr`.
"""

from pathlib import Path

import pymupdf
from rapidocr_onnxruntime import RapidOCR

PROJECT_ROOT = Path(__file__).resolve().parent.parent #the __file__ here means that the library pathlib takes the path of 
# THIS exact file. 
#Resolve transform it to an absolut path
#.parent.parent goes to the root of the project. 
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "ocr"

# Same file names that scripts/download_models.py writes.
REC_MODEL_FILE = "latin_PP-OCRv5_rec_mobile.onnx"
REC_DICT_FILE = "ppocrv5_latin_dict.txt"

# 200 dpi was enough to read every line of our test scans correctly;
# going higher made OCR slower without improving the text.
DEFAULT_DPI = 200


class OcrEngine:
    """Load the OCR model once and reuse it for every page.

    Loading the model takes time, so we keep it in memory inside this
    object instead of reloading it for each page.
    """

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, dpi: int = DEFAULT_DPI):
        model_path = model_dir / REC_MODEL_FILE
        dict_path = model_dir / REC_DICT_FILE
        for path in (model_path, dict_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"OCR model file missing: {path}. "
                    "Run: python scripts/download_models.py"
                )

        # We replace only the recognition model (the part that turns a picture
        # of a line into letters). The bundled default is trained on Chinese and
        # drops spaces between words; the latin model keeps spaces and accents.
        # Text detection (finding where the lines are) stays the bundled default.
        self._engine = RapidOCR(
            rec_model_path=str(model_path),
            rec_keys_path=str(dict_path),
        )
        self.dpi = dpi

    def read_image(self, image: bytes) -> str:
        """Return the text found in an image (PNG/JPEG bytes), one line per row."""
        result, _timings = self._engine(image)
        if not result:
            # RapidOCR returns None when it finds no text (e.g. a blank page).
            return ""
        # Each item is [box_coordinates, text, confidence]. RapidOCR already
        # returns lines from top to bottom, so we only keep the text.
        return "\n".join(text for _box, text, _confidence in result)

    def read_page(self, pdf_path: str | Path, page_number: int) -> str:
        """Render one PDF page (1-based number) as an image and read its text."""
        with pymupdf.open(pdf_path, filetype="pdf") as document:
            if not 1 <= page_number <= document.page_count:
                raise ValueError(
                    f"Page {page_number} does not exist "
                    f"(the PDF has {document.page_count} pages)"
                )
            page = document[page_number - 1]  # PyMuPDF counts from 0
            pixmap = page.get_pixmap(dpi=self.dpi)
            # PNG bytes are the simplest exchange format: RapidOCR decodes them
            # itself, so we avoid converting pixel arrays and colour channels.
            image = pixmap.tobytes("png")
        return self.read_image(image)
