# PII De-identification on CPU

Local pipeline (CPU only, no external APIs) that de-identifies PDF documents.
Full project description, hypothesis, datasets and phases: see docs/PROJECT.md.
Read it before starting a new phase.

## How to work with me
- I am learning. Explain choices simply, in Italian, in your replies.
- Code, variable names, comments and docstrings: English only.
- Comments explain WHY a choice was made, not just what the code does.
- One module at a time. Propose a plan first and wait for my confirmation.

## Code rules (production-style, no notebooks)
- Modular code in src/, one responsibility per file. main.py is only the entry point.
- Plain functions for one-shot operations (PDF parsing, metrics).
- Use classes where they organise the code better or hold state in memory
  (e.g. OcrEngine and analyzer.py load their models once).
- Prefer simple, readable code over clever tricks (no functools.lru_cache & co.).
- Modules in src/ never print: they take inputs and return data.
- Type hints, short docstrings, clean and simple code.
- One test file in tests/ for each module.

## Project structure
- src/pdf_extractor.py, ocr.py, recognizers.py, analyzer.py,
  anonymizer.py, dataset_loaders.py, metrics.py
- No chunking.py: Presidio's GLiNERRecognizer already splits long texts
  (chunk_size=250, chunk_overlap=50 characters). Expose these as analyzer
  parameters and measure their effect in Phase 3 instead of re-implementing.
- experiments/run_benchmark.py: baseline (spaCy) vs hybrid (GLiNER)
- scripts/download_models.py: downloads models into models/ (git-ignored).
  OCR uses RapidOCR with the latin_PP-OCRv5 recognition model: the bundled
  Chinese model drops spaces between words (EN/IT/NL text).
- main.py: PDF -> anonymized .txt in data/results/. Default backend gliner
  (to be confirmed by Phase 3 numbers). Sets HF_HUB_OFFLINE=1: no network.
- scripts/walkthrough.py: prints the data at every pipeline step (demo PDF,
  fake data only: it prints the PII it finds).
- analyzer.py takes a backend parameter ("spacy" | "gliner") so both
  experiments share the same code.

## Data
- data/raw/ is read-only. Never modify those files.
- TAB: data/raw/tab/. Use echr_dev for tuning, echr_test only for final numbers.
- ai4privacy: only the validation file per language (~27 MB), fixed random
  sample of 500 texts (seed 42). Downloaded to the Hugging Face cache.
- TAB gold = DIRECT + QUASI mentions (NO_MASK excluded). One span per
  annotator, recall micro-averaged over annotators (as in TAB's official
  evaluation_TAB.py): no own IAA computation, no merging of annotators.

## Metrics
Entity-level Precision, Recall, F1, F2 (recall-weighted), seconds per page/document.
Recall matters most: a missed PII is a potential data breach.
Main metric is label-agnostic: "was this gold span hidden, yes or no?".
Per-label scores are secondary (dataset labels differ from Presidio's).

## Current phase
Phase 2 (prototype) complete. Phase 3 (experiment) in progress.
Done: dataset_loaders.py, metrics.py, experiments/run_benchmark.py (all 3 steps;
preview prints are behind --show).
Metric rules decided: a gold span is hidden if all its characters are covered,
ignoring titles/field words (metrics.IGNORED_WORDS) and punctuation (as TAB).
Precision is computed on merged predicted regions (what actually gets hidden).
Next: read the full dev results, error analysis (false negatives), tuning on
dev only, then the final run on echr_test.
