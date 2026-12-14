"""Local web page: drag a PDF in, get the anonymized text back.

    uv run app.py

The page opens in the browser, but the server is this program, on this
computer. The PDF is never sent over the internet.
"""

import os
import tempfile
from pathlib import Path

# Gradio writes every uploaded file to disk. We give it a private folder that
# Python deletes when the program ends, because uploads contain personal data.
TEMP_FOLDER = tempfile.TemporaryDirectory(prefix="pdf-anonymizer-")

# These must be set BEFORE importing Gradio and the analyzer, which read them
# at import time. "Nothing leaves your machine" also means no usage statistics
# and no check for model updates.
os.environ["GRADIO_TEMP_DIR"] = TEMP_FOLDER.name
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"

from collections import Counter  # noqa: E402  (imports after the lines above on purpose)

import gradio as gr  # noqa: E402

from src.pipeline import PdfAnonymizer, join_pages  # noqa: E402

BACKEND_CHOICES = [
    ("Safer: misses less personal data (GLiNER)", "gliner"),
    ("Faster: text is easier to read (spaCy)", "spacy"),
]

# Models stay in memory after the first use: only the first PDF waits for them.
_anonymizers: dict[str, PdfAnonymizer] = {}


def get_anonymizer(backend: str) -> PdfAnonymizer:
    """Return the anonymizer for a backend, loading its models only once."""
    if backend not in _anonymizers:
        _anonymizers[backend] = PdfAnonymizer(backend=backend)
    return _anonymizers[backend]


def anonymize_upload(pdf_path: str, backend: str) -> tuple[None, str, str, str]:
    """Anonymize an uploaded PDF, then delete the uploaded copy.

    Returns the new content of: upload area, summary, text box, download.
    """
    pdf = Path(pdf_path)
    try:
        pages = get_anonymizer(backend).anonymize_pdf(pdf)
    except (ValueError, FileNotFoundError) as error:
        # Expected problems (password, broken PDF, missing models): show the
        # reason on the page instead of a generic "Error".
        raise gr.Error(str(error)) from error
    finally:
        # Also when something fails: the copy holds the original personal data.
        pdf.unlink(missing_ok=True)

    text = join_pages(pages)
    output_folder = Path(tempfile.mkdtemp(dir=TEMP_FOLDER.name))
    output = output_folder / f"{pdf.stem}.anonymized.txt"
    output.write_text(text, encoding="utf-8")

    counts = Counter(type_ for page in pages for type_ in page.replaced_types)
    details = ", ".join(f"{type_}: {count}" for type_, count in counts.most_common())
    summary = f"**{counts.total()} items hidden in {len(pages)} page(s).** {details}"
    # None empties the upload area, ready for the next PDF.
    return None, summary, text, str(output)


def build_page() -> gr.Blocks:
    """Describe the web page: what is on it and what happens on upload."""
    with gr.Blocks(title="PDF Anonymizer") as page:
        gr.Markdown(
            "# PDF Anonymizer\n"
            "**This page runs on your computer. Your PDF is not sent anywhere.**\n\n"
            "Input: a PDF. Output: a text file (`.txt`) with personal data replaced "
            "by its type, like `<PERSON>`. Always check the result before sharing it: "
            "no tool finds everything."
        )
        backend = gr.Radio(BACKEND_CHOICES, value="gliner", label="1. Choose the mode")
        upload = gr.File(label="2. Drop your PDF here", file_types=[".pdf"])
        summary = gr.Markdown()
        text = gr.Textbox(label="Anonymized text", lines=15, max_lines=30, buttons=["copy"])
        download = gr.File(label="3. Download the .txt", interactive=False)

        # Dropping the file starts the work: no extra button to press.
        upload.upload(
            anonymize_upload,
            inputs=[upload, backend],
            outputs=[upload, summary, text, download],
        )
    return page


def main() -> None:
    print("Loading the models (about 15 seconds)...")
    get_anonymizer("gliner")
    build_page().launch(
        server_name="127.0.0.1",  # only this computer can open the page
        share=False,  # no public link
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
