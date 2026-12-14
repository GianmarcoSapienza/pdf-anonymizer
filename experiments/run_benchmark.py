"""Benchmark: rules + spaCy (baseline) vs rules + GLiNER (hybrid).

    python experiments/run_benchmark.py                   # both datasets, full run
    python experiments/run_benchmark.py --limit 20        # quick try: 20 texts each
    python experiments/run_benchmark.py --dataset tab     # one dataset only
    python experiments/run_benchmark.py --show            # also print gold vs found

    python experiments/run_benchmark.py --dataset tab --split test   # final numbers

TAB uses the dev split by default. echr_test is for the final numbers only:
changing rules or labels after looking at it would make its numbers dishonest.

Built step by step:
    [done] Step 1: load the datasets
    [done] Step 2: gold vs found spans side by side (now behind --show)
    [done] Step 3: Precision, Recall, F1, F2 and seconds per document
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Running "python experiments/run_benchmark.py" puts only experiments/ on
# Python's import path; adding the project root lets us import src/.
sys.path.insert(0, str(PROJECT_ROOT))

from presidio_analyzer import RecognizerResult  # noqa: E402

from src.analyzer import BACKENDS, PiiAnalyzer  # noqa: E402
from src.dataset_loaders import Example, GoldSpan, load_ai4privacy, load_tab  # noqa: E402
from src.metrics import Scores, evaluate, merge_predictions, required_offsets  # noqa: E402

# How much of a long text to print with --show: TAB cases are thousands of characters.
PREVIEW_CHARS = 600


def predict(
    analyzer: PiiAnalyzer, examples: list[Example]
) -> tuple[list[list[RecognizerResult]], float]:
    """Run the analyzer on every text; return predictions and seconds per document."""
    start = time.perf_counter()
    predictions = [analyzer.analyze(example.text) for example in examples]
    # Only analysis is timed: models are loaded before, once, as in main.py.
    seconds_per_doc = (time.perf_counter() - start) / len(examples)
    return predictions, seconds_per_doc


def describe(gold: GoldSpan, text: str, found: list[RecognizerResult]) -> str:
    """One cell of the --show table: HIDDEN, PARTIAL or MISSED.

    Uses the same rule as metrics.py, so what you see matches what is counted.
    """
    masked = {o for start, end in merge_predictions(found) for o in range(start, end)}
    overlapping = [r for r in found if r.start < gold.end and r.end > gold.start]
    if required_offsets(text, gold) <= masked:
        return f"HIDDEN  {overlapping[0].entity_type}" if overlapping else "HIDDEN"
    if overlapping:
        # Show what the model actually found, to see where the borders differ.
        return f"PARTIAL {text[overlapping[0].start:overlapping[0].end]!r}"
    return "MISSED"


def show_example(
    name: str, example: Example, found_by_backend: dict[str, list[RecognizerResult]]
) -> None:
    """Print a text preview, then gold vs found spans for every backend.

    Datasets are public (synthetic texts and published court cases),
    so printing their PII here is fine; never do this with real documents.
    """
    text = example.text
    print(f"\n{'=' * 100}\n{name} - example {example.example_id}\n{'=' * 100}")
    print(f"TEXT ({len(text)} characters, first {min(len(text), PREVIEW_CHARS)} shown):")
    print(text[:PREVIEW_CHARS])

    # TAB lists the same span once per annotator: show it once, with who marked it.
    annotators_by_span: dict[tuple[int, int, str], list[str]] = {}
    for span in example.spans:
        if span.end <= PREVIEW_CHARS:
            key = (span.start, span.end, span.label)
            annotators_by_span.setdefault(key, []).append(span.annotator or "")

    print(f"\n{'GOLD (what humans marked)':<48}", end="")
    print("".join(f"{backend:<32}" for backend in found_by_backend))
    for (start, end, label), annotators in sorted(annotators_by_span.items()):
        gold = GoldSpan(start, end, label)
        who = f" [{', '.join(a.replace('annotator', 'a') for a in annotators)}]" if annotators[0] else ""
        cell = f"{text[start:end]!r:<26.26} {label:<9}{who}"
        print(f"{cell:<48}", end="")
        for found in found_by_backend.values():
            print(f"{describe(gold, text, found):<32.32}", end="")
        print()

    # Found spans that touch no gold span: possible false positives.
    for backend, found in found_by_backend.items():
        extra = [
            f"{r.entity_type} {text[r.start:r.end]!r}"
            for r in found
            if r.end <= PREVIEW_CHARS
            and not any(r.start < s.end and r.end > s.start for s in example.spans)
        ]
        print(f"\nFound by {backend} but not in gold: {extra or 'none'}")


def print_results(results: dict[tuple[str, str], tuple[Scores, float]]) -> None:
    """Main table, then recall per gold label (secondary, for error analysis)."""
    print(f"\n{'=' * 100}\nRESULTS (label-agnostic: was the PII hidden?)\n{'=' * 100}")
    print(
        f"{'dataset':<12}{'backend':<9}{'gold':>7}{'recall':>9}{'precision':>11}"
        f"{'F1':>8}{'F2':>8}{'s/doc':>9}"
    )
    for (dataset, backend), (scores, seconds) in results.items():
        print(
            f"{dataset:<12}{backend:<9}{scores.gold_total:>7}{scores.recall:>9.3f}"
            f"{scores.precision:>11.3f}{scores.f1:>8.3f}{scores.f2:>8.3f}{seconds:>9.3f}"
        )

    # DIRECT vs QUASI exists only in TAB.
    by_identifier = {key: s.recall_by_identifier for key, (s, _) in results.items()}
    if any(by_identifier.values()):
        print(f"\nRecall by identifier type\n{'dataset':<12}{'backend':<9}{'DIRECT':>9}{'QUASI':>9}")
        for (dataset, backend), recall in by_identifier.items():
            if recall:
                print(f"{dataset:<12}{backend:<9}{recall['DIRECT']:>9.3f}{recall['QUASI']:>9.3f}")

    for dataset in dict.fromkeys(dataset for dataset, _ in results):
        backends = [backend for d, backend in results if d == dataset]
        labels = results[(dataset, backends[0])][0].recall_by_label
        print(f"\nRecall by gold label - {dataset}")
        print(f"{'label':<16}" + "".join(f"{backend:>9}" for backend in backends))
        for label in labels:
            row = "".join(
                f"{results[(dataset, backend)][0].recall_by_label[label]:>9.3f}"
                for backend in backends
            )
            print(f"{label:<16}{row}")


def main() -> None:
    parser = argparse.ArgumentParser(description="spaCy vs GLiNER benchmark.")
    parser.add_argument("--dataset", choices=("all", "ai4privacy", "tab"), default="all")
    parser.add_argument(
        "--split", choices=("dev", "test"), default="dev", help="TAB split (test: final run only)"
    )
    parser.add_argument("--limit", type=int, help="max texts per dataset (quick runs)")
    parser.add_argument("--show", action="store_true", help="print gold vs found for one example")
    args = parser.parse_args()

    # Step 1: load the datasets.
    datasets: dict[str, list[Example]] = {}
    if args.dataset in ("all", "ai4privacy"):
        datasets["ai4privacy"] = load_ai4privacy(language="en", limit=args.limit or 500)
    if args.dataset in ("all", "tab"):
        # The split is part of the name, so a printed table always says which one it is.
        datasets[f"tab-{args.split}"] = load_tab(split=args.split, limit=args.limit)
    for name, examples in datasets.items():
        print(f"{name}: {len(examples)} texts, {sum(len(e.spans) for e in examples)} gold spans")

    # Load both analyzers once, before any timing.
    print("\nLoading analyzers (GLiNER takes ~15 s)...")
    analyzers = {backend: PiiAnalyzer(backend=backend) for backend in BACKENDS}

    # Step 2 + 3: predict on every text, then score.
    results: dict[tuple[str, str], tuple[Scores, float]] = {}
    for name, examples in datasets.items():
        predictions_by_backend = {}
        for backend, analyzer in analyzers.items():
            print(f"Analyzing {name} with {backend}...")
            predictions, seconds = predict(analyzer, examples)
            predictions_by_backend[backend] = predictions
            results[(name, backend)] = (evaluate(examples, predictions), seconds)

        if args.show:
            show_example(
                name,
                examples[0],
                {backend: preds[0] for backend, preds in predictions_by_backend.items()},
            )

    print_results(results)


if __name__ == "__main__":
    main()
