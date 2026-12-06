"""Download every model the pipeline needs.

Run once after cloning the project:
    python scripts/download_models.py

Models are not committed to git (they are large and versioned upstream),
so this script is the single, reproducible way to get them. After this
step the whole pipeline runs offline.
"""

import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_MODEL_DIR = PROJECT_ROOT / "models" / "ocr"

# Official RapidOCR model repository on ModelScope.
MODELSCOPE_URL = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master"

# The "latin" recognition model reads English, Italian, Dutch, French, German
# and Spanish, keeping spaces and accents. The default model bundled with
# RapidOCR is trained mostly on Chinese and drops spaces between words,
# which would hide names like "John Miller" from the NER models.
OCR_FILES = {
    "latin_PP-OCRv5_rec_mobile.onnx":
        f"{MODELSCOPE_URL}/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
    "ppocrv5_latin_dict.txt":
        f"{MODELSCOPE_URL}/paddle/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile/ppocrv5_latin_dict.txt",
}

# Same names used in src/analyzer.py.
SPACY_MODELS = ["en_core_web_lg"]
GLINER_MODEL = "urchade/gliner_multi_pii-v1"


def download(url: str, destination: Path) -> None:
    """Download a file, writing to a temporary name first."""
    # Writing to ".part" and renaming at the end means an interrupted
    # download never leaves a broken file that looks complete.
    partial = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.rename(destination)


def download_ocr_models() -> None:
    OCR_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in OCR_FILES.items():
        destination = OCR_MODEL_DIR / filename
        if destination.exists():
            print(f"Already present: {destination}")
            continue
        print(f"Downloading {filename} ...")
        download(url, destination)
        print(f"Saved: {destination}")


def download_spacy_models() -> None:
    # spaCy models are installed as Python packages, so spaCy's own
    # downloader is the right tool (it picks the version matching spaCy).
    import spacy

    for model_name in SPACY_MODELS:
        if spacy.util.is_package(model_name):
            print(f"Already present: spaCy {model_name}")
            continue
        print(f"Downloading spaCy {model_name} ...")
        spacy.cli.download(model_name)


def download_gliner_model() -> None:
    # GLiNER (~1.2 GB) is stored in the Hugging Face cache
    # (~/.cache/huggingface). Loading it once downloads the weights and the
    # tokenizer it depends on; later loads read from the cache, offline.
    from gliner import GLiNER

    print(f"Downloading/checking GLiNER {GLINER_MODEL} (~1.2 GB the first time) ...")
    GLiNER.from_pretrained(GLINER_MODEL)
    print(f"Ready: GLiNER {GLINER_MODEL}")


def main() -> None:
    download_ocr_models()
    download_spacy_models()
    download_gliner_model()


if __name__ == "__main__":
    main()
