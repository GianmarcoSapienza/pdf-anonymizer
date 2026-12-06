# pdf-anonymizer

Local PDF de-identification on CPU with Presidio, spaCy and GLiNER.
No data leaves your machine.

## Setup

```bash
python -m venv pdfanonvenv
source pdfanonvenv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py   # one-time: OCR model into models/
```

## Run the tests

```bash
python -m pytest tests/ -v
```
