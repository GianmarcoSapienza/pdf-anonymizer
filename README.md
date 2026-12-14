# pdf-anonymizer

Remove personal data (PII) from PDF documents **locally, on CPU**, before
sending them to an LLM or a third-party service. No document text leaves
your machine.

**Input: a PDF** (digital or scanned). **Output: a plain text file (`.txt`)**
where each PII is replaced by its type, e.g. `<PERSON>`. The text is what an
LLM needs; the tool does not produce a redacted PDF, so layout, tables and
images are not preserved.

> **Status: work in progress.** The pipeline works end to end and has been
> benchmarked: tuned on the development data, then run on the TAB test split.

## How to use

You drag a PDF into a page in your browser and download the anonymized text.
The page looks like a website, but it runs on **your own computer**: your PDF
is not uploaded to the internet.

![The local page after anonymizing a demo invoice with fake data](docs/images/app.png)

### 1. Install (only once)

You need about 4 GB of free disk space and an internet connection.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a free
   tool that installs Python and everything else for you. Open the Terminal
   (PowerShell on Windows) and paste:

   ```bash
   # macOS and Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   ```powershell
   # Windows
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Then close the terminal and open it again.

2. Download this project: green **Code** button at the top of this page →
   **Download ZIP**, then unzip it. Or, if you use git:
   `git clone https://github.com/GianmarcoSapienza/pdf-anonymizer.git`

3. In the terminal, go into the project folder: type `cd `, drag the folder
   into the terminal window and press Enter. Then download the models:

   ```bash
   uv run scripts/download_models.py
   ```

   This can take several minutes.

### 2. Anonymize a PDF

From the project folder:

```bash
uv run app.py
```

1. After about 15 seconds the page opens in your browser. If it does not,
   open the address shown in the terminal (usually http://127.0.0.1:7860).
2. Choose the mode, then drag your PDF into the box. It starts by itself.
3. Check the text, then copy it or download the `.txt` file.
4. To stop, press `Ctrl+C` in the terminal.

**Always read the result before sharing it:** no tool finds everything.
For now it works with **English** documents.

The page works offline too: turn off the Wi-Fi and try it. The copy of your
PDF used by the page is deleted as soon as the text is ready.

### From the terminal, without the page

```bash
uv run main.py path/to/file.pdf                    # rules + GLiNER (default)
uv run main.py path/to/file.pdf --backend spacy    # rules + spaCy (faster)
uv run scripts/walkthrough.py                      # every step, on a demo PDF with fake data
```

The result is saved in `data/results/<name>.anonymized.txt`.

**Which backend?**
- `gliner` (default): **safer**. It misses less personal data, especially
  names and addresses.
- `spacy`: **faster, and the text stays easier to read**, because it hides
  fewer harmless words. But it misses more personal data.

<details>
<summary>Without uv (pip and a virtual environment)</summary>

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
python app.py
```
</details>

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
| `src/recognizers.py` | Rules with checksum validation: IBAN (mod 97), Italian Codice Fiscale and Partita IVA, Dutch BSN (11-proef), credit cards, email, phone, IP, URL. Format only: European Court of Human Rights case numbers |
| `src/analyzer.py` | Microsoft Presidio engine: the rules + one NER backend (`spacy` or `gliner`) |
| `src/anonymizer.py` | Replaces each PII with its type, resolving overlapping detections |
| `src/pipeline.py` | Runs all the steps above on a PDF; used by both `app.py` (web page) and `main.py` (terminal) |
| `src/dataset_loaders.py`, `src/metrics.py` | Benchmark data and scoring |

## Benchmark

```bash
uv run --group dev experiments/run_benchmark.py            # ai4privacy + TAB dev, ~10 min on a laptop CPU
uv run --group dev experiments/run_benchmark.py --limit 20 --show
uv run --group dev experiments/run_benchmark.py --dataset tab --split test   # final numbers
uv run --group dev pytest tests/                           # 89 tests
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

**Direct vs quasi identifiers (TAB only).** A *direct* identifier, such as a
full name or a case number, reveals the person on its own. A *quasi*
identifier, such as a date or a city, does so only combined with others.
Missing a direct one is worse, so their recall is reported separately.

### Final results (TAB test, 127 cases)

Run once, after all tuning was finished.

| Backend | Direct recall | Quasi recall | Recall | Precision | F1 | F2 | s/doc |
|---|---|---|---|---|---|---|---|
| rules + spaCy | 0.984 | 0.852 | 0.862 | **0.677** | **0.758** | **0.817** | **0.116** |
| rules + GLiNER | **0.990** | **0.881** | **0.889** | 0.454 | 0.601 | 0.746 | 2.875 |

### Development results (used for tuning)

| Dataset | Backend | Direct recall | Quasi recall | Recall | Precision | F1 | F2 | s/doc |
|---|---|---|---|---|---|---|---|---|
| TAB dev (127 cases) | rules + spaCy | 0.956 | 0.864 | 0.871 | **0.685** | **0.767** | **0.826** | **0.115** |
| TAB dev (127 cases) | rules + GLiNER | **0.986** | **0.887** | **0.894** | 0.455 | 0.603 | 0.750 | 2.955 |
| ai4privacy (500 texts) | rules + spaCy | - | - | 0.363 | **0.777** | 0.495 | 0.407 | **0.013** |
| ai4privacy (500 texts) | rules + GLiNER | - | - | **0.640** | 0.602 | **0.621** | **0.632** | 0.259 |

What tuning changed (recall on the development data):

| Change | Dataset | spaCy | GLiNER |
|---|---|---|---|
| Ask GLiNER for `time` | ai4privacy | 0.363 (unchanged) | 0.569 → 0.640 |
| Ask GLiNER for `time` | TAB dev | 0.767 (unchanged) | 0.753 → 0.787 |
| Rule for case numbers | TAB dev | 0.767 → 0.871 | 0.787 → 0.894 |

### What the numbers say

- **The hypothesis holds for recall, only partly for F2.** GLiNER has higher
  recall on both datasets. Its F2 is higher on ai4privacy but lower on TAB,
  where more than half of the regions it hides were not marked as PII.
- **On TAB test the two are close on direct identifiers** (0.990 vs 0.984).
  GLiNER's lead is larger on persons (0.980 vs 0.876) and organizations
  (0.941 vs 0.770); spaCy is better on dates (0.988 vs 0.934).
- **On ai4privacy GLiNER is far ahead**: it finds 96-100% of names, spaCy
  30-60%. These are short texts, often forms and lists.
- **Cost:** on long court cases GLiNER is ~25x slower (about 3 s per case).

### Why GLiNER is the default

On TAB, spaCy is faster and has a better F2. So why GLiNER? Because the two
datasets are very different:

| | TAB dev | ai4privacy |
|---|---|---|
| Type of text | Court cases, written in full sentences | Emails, forms, lists and tables (synthetic) |
| Typical length | ~4,000 characters | ~430 characters |
| What must be hidden | 45% dates, 20% people, 12% case numbers | Names, addresses, usernames, ID numbers and more |
| Names found by spaCy | 89% | 39% |
| Names found by GLiNER | 99% | 97% |

- **TAB is easier for spaCy.** Almost half of the data to hide are dates, and
  spaCy finds 99% of them. Without dates, spaCy finds about 78% of the
  personal data and GLiNER about 86%.
- **Forms are harder for spaCy.** It uses the words around a name to
  recognize it. In a form there is often only `Name: Fichtner`.
- **spaCy can only find a fixed list of things**, and street addresses are
  not on it. With GLiNER we choose what to look for: it finds 86% of the
  streets, spaCy 24%.
- **Invoices, contracts and CVs are our goal.** They contain many names and
  addresses in fields and tables, so we expect them to be more like
  ai4privacy than like a court case. We have not tested this yet.
- **Missing a name is worse than hiding one word too many.** A hidden word
  makes the text harder to read. A missed name is sent to the LLM.

If your document is a long text with full sentences, like a court case,
spaCy also works well: use `--backend spacy`.

We chose GLiNER using the development data, before running the final test.

### How far to trust these numbers

- The case-number rule targets one court's format. It explains about 10
  points of TAB recall and will not help on invoices or CVs.
- ai4privacy has no separate test set here: the `time` label was chosen
  looking at the same 500 texts, so those numbers may be optimistic.
- Neither dataset contains real invoices, contracts or CVs, and OCR errors
  are not measured.

## Known limitations and next steps

Done:
- [x] Ask GLiNER for times (`TIME` recall on ai4privacy: 3.7% → 94.9%)
- [x] Rule for case numbers (`CODE` recall on TAB dev: 5-8% → 98.5%)
- [x] Separate recall for direct and quasi identifiers on TAB
- [x] Final numbers on the TAB test split
- [x] Run without managing a virtual environment (`uv`)
- [x] Local web page: drag and drop a PDF, processed on your own computer

Known limitations:
- The app has been tested on a Mac with Apple Silicon only (macOS 14
  or newer is required). Windows and Linux
  should work but are not tested. Older Intel Macs are not supported, because
  PyTorch no longer supports them.
- **More datasets are needed to confirm the default backend.** The two used
  here disagree on F2, and the one where spaCy does best (TAB) is mostly
  dates and case numbers: only 7% of its PII are direct identifiers.
  ai4privacy does not label direct and quasi identifiers, so that split
  cannot be compared across datasets.
- No real invoices, contracts or CVs have been tested: they are the target
  documents, so they are the most important data missing.

Next:
- [ ] Benchmark on more datasets, closer to invoices, contracts and CVs
- [ ] Redacted PDF as output (today the output is text only)
- [ ] Phone numbers and ID documents (ai4privacy recall is still 13-37%)
- [ ] Italian and Dutch (spaCy models, context words, ai4privacy subsets)
- [ ] Reversible pseudonymization (`[PERSON_1]`, `[PERSON_2]` + local map)

## License

This project's code is released under the [Apache License 2.0](LICENSE).

It depends on [PyMuPDF](https://pymupdf.readthedocs.io), which is licensed
under **AGPL-3.0** (or a commercial license from Artifex). If you distribute
or offer as a network service an application that includes PyMuPDF, you
must comply with the AGPL-3.0 terms for the whole application. Other main
dependencies (Presidio, spaCy, GLiNER, RapidOCR) are MIT or Apache 2.0.
