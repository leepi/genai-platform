"""Run the RAG eval harness over the golden set and print a report plus a
pass/fail gate suitable for CI.

    python -m examples.run_evals
"""
from pathlib import Path

from genai_platform.config import get_embed_provider
from genai_platform.evals import evaluate_rag, load_dataset

DATASET = Path(__file__).resolve().parent.parent / "genai_platform" / "evals" / "datasets" / "rag_golden.json"


def main() -> None:
    dataset = load_dataset(DATASET)
    report = evaluate_rag(get_embed_provider(), dataset, k=3, rerank=True)
    print("OVERALL:", report.summary())
    print(f"GATE   : {'PASS' if report.passed() else 'FAIL'} "
          f"(recall>=0.8 and coverage>=0.6)\n")
    for row in report.per_question:
        print(f"- {row['q']}")
        print(f"    retrieved={row['retrieved']} relevant={row['relevant']} "
              f"recall={row['recall']} precision={row['precision']} "
              f"rr={row['rr']} coverage={row['coverage']}")


if __name__ == "__main__":
    main()
