# pdf-anonymizer

Remove personal data (PII) from PDF documents **locally, on CPU**, before
sending them to an LLM or a third-party service. No document text leaves
your machine.

> **Status: work in progress.** The pipeline works end to end; benchmark
> numbers below are preliminary (the test was performed on the development split, no tuning has been done yet, but it's gonna come with future commits).

## Why

Companies might like to use LLM APIs on contracts, invoices and CVs, but
those documents contain personal data, and the GDPR limits sending it to
external providers. This project tests whether a lightweight, CPU-only
pipeline can hide that data first.

**Hypothesis:** deterministic rules (regex + checksums) combined with a
zero-shot NER model (GLiNER) find more PII than the same rules combined
with a classic NER model (spaCy), at an acceptable CPU latency.

Recall matters most: a missed PII is a potential data breach, while a
false positive only removes part of the semantic meaning of the sentence. Hence the F2 score, which
weighs recall twice as much as precision.

## How it works

```
PDF ──► pdf_extractor ──► text layer ─────────────┐
           │ (page with no text = scan)            │
           └──────────► ocr (RapidOCR) ────────────┤
                                                   ▼
                     analyzer = rules + NER model (spaCy | GLiNER)
                                                   │  PII positions
                                                   ▼
                     anonymizer ──► "Pay <PERSON> on <IBAN_CODE>."
```

| Module | Role |
|---|---|
| `src/pdf_extractor.py` | Reads the digital text of each page; flags scanned pages |
| `src/ocr.py` | Reads scanned pages (RapidOCR, after testing we choose theLatin model: it keeps spaces and accents) |
| `src/recognizers.py` | Rules with checksum validation: IBAN (mod 97), Italian Codice Fiscale and Partita IVA, Dutch BSN (11-proef), credit cards, email, phone, IP, URL |
| `src/analyzer.py` | Microsoft Presidio engine: the rules + one NER backend (`spacy` or `gliner`) |
| `src/anonymizer.py` | Replaces each PII with its type, resolving overlapping detections |
| `src/dataset_loaders.py`, `src/metrics.py` | Benchmark data and scoring |

## Installation

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py   # one-time: OCR, spaCy and GLiNER (~1.2 GB) models
python -m pytest tests/             # 75 tests
```

After the download step the pipeline runs fully offline.

## Usage

```bash
# Anonymize a PDF -> data/results/<name>.anonymized.txt
python main.py path/to/file.pdf                    # rules + GLiNER (default)
python main.py path/to/file.pdf --backend spacy    # rules + spaCy

# See what happens at every step, on a demo PDF with fake data
python scripts/walkthrough.py
```

## Benchmark

```bash
python experiments/run_benchmark.py            # full run, ~6 min on a laptop CPU
python experiments/run_benchmark.py --limit 20 --show
```

Datasets:
- [ai4privacy/pii-masking-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k):
  synthetic texts, 500 English validation samples (downloaded automatically).
- [TAB, Text Anonymization Benchmark](https://github.com/NorskRegnesentral/text-anonymization-benchmark)
  (Pilán et al., 2022): real European Court of Human Rights cases. Download
  `echr_dev.json` and `echr_test.json` into `data/raw/tab/`.

Metric: **label-agnostic**, "was this PII hidden, yes or no?". A PII counts
as hidden when all its characters are masked, ignoring titles such as "Mr"
and punctuation (same rule as TAB's official evaluation). On TAB, recall is
micro-averaged over annotators, as in the official evaluation.

### Preliminary results (TAB dev split, no tuning yet)

| Dataset | Backend | Recall | Precision | F2 | s/doc |
|---|---|---|---|---|---|
| ai4privacy (500 texts) | rules + spaCy | 0.363 | 0.777 | 0.407 | 0.010 |
| ai4privacy (500 texts) | rules + GLiNER | **0.569** | 0.603 | **0.576** | 0.203 |
| TAB dev (127 cases) | rules + spaCy | **0.767** | 0.669 | **0.745** | 0.079 |
| TAB dev (127 cases) | rules + GLiNER | 0.753 | 0.441 | 0.660 | 2.295 |

What these first numbers say:
- On ai4privacy GLiNER finds 57% more PII; on person names recall goes
  from ~30-45% (spaCy) to ~97%.
- On TAB the overall picture is mixed: GLiNER is better on persons
  (98.7% vs 89.4%) but worse on dates, with lower precision and ~30x
  slower on long documents.

## Known limitations and next steps
Some of these next steps will be included in the next commits, to try to improve the model and provide the best options if the users want to use it. 

- [ ] GLiNER is not asked for times yet (`TIME` recall 3.7% on ai4privacy)
- [ ] Separate recall for direct vs quasi identifiers on TAB
- [ ] Rule for case/application numbers (TAB `CODE` recall ~8%)
- [ ] Final numbers on the TAB test split
- [ ] Italian and Dutch (spaCy models, context words, ai4privacy subsets)
- [ ] Reversible pseudonymization (`[PERSON_1]`, `[PERSON_2]` + local map)

## License

This project's code is released under the [Apache License 2.0](LICENSE).

It depends on [PyMuPDF](https://pymupdf.readthedocs.io), which is licensed
under **AGPL-3.0** (or a commercial license from Artifex). If you distribute
or offer as a network service an application that includes PyMuPDF, you
must comply with the AGPL-3.0 terms for the whole application. Other main
dependencies (Presidio, spaCy, GLiNER, RapidOCR) are MIT or Apache 2.0.
