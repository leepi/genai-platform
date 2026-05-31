"""Evaluation harness. Computes retrieval metrics (recall@k, precision@k, MRR)
and generation metrics (key-term coverage via the lexical judge) over a golden
set, then prints a report and returns structured results suitable for a CI gate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..providers.base import LLMProvider, Message
from ..retrieval import HybridStore, chunk_document
from .judges import lexical_judge


@dataclass
class EvalReport:
    recall_at_k: float
    precision_at_k: float
    mrr: float
    answer_coverage: float
    per_question: list[dict] = field(default_factory=list)

    def passed(self, recall_min: float = 0.8, coverage_min: float = 0.6) -> bool:
        return self.recall_at_k >= recall_min and self.answer_coverage >= coverage_min

    def summary(self) -> str:
        return (
            f"recall@k={self.recall_at_k:.2f}  precision@k={self.precision_at_k:.2f}  "
            f"mrr={self.mrr:.2f}  answer_coverage={self.answer_coverage:.2f}"
        )


def load_dataset(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def evaluate_rag(
    provider: LLMProvider,
    dataset: dict,
    k: int = 3,
    rerank: bool = True,
) -> EvalReport:
    store = HybridStore(provider)
    for doc in dataset["corpus"]:
        store.add(chunk_document(doc["doc_id"], doc["text"], target_tokens=120))

    recalls, precisions, rrs, coverages, rows = [], [], [], [], []
    for item in dataset["questions"]:
        hits = store.search(item["q"], k=k, rerank=rerank)
        retrieved_docs = [h.chunk.doc_id for h in hits]
        relevant = set(item["relevant_docs"])

        found = relevant & set(retrieved_docs)
        recall = len(found) / len(relevant) if relevant else 0.0
        precision = len(found) / len(retrieved_docs) if retrieved_docs else 0.0
        rr = 0.0
        for rank, d in enumerate(retrieved_docs, start=1):
            if d in relevant:
                rr = 1 / rank
                break

        context = "\n".join(h.chunk.text for h in hits)
        prompt = (
            f"Answer the question using only this context.\n\nContext:\n{context}\n\n"
            f"Question: {item['q']}"
        )
        answer = provider.complete([Message("user", prompt)]).text
        coverage = lexical_judge(answer + " " + context, item.get("answer_contains", []))

        recalls.append(recall)
        precisions.append(precision)
        rrs.append(rr)
        coverages.append(coverage)
        rows.append(
            {
                "q": item["q"],
                "retrieved": retrieved_docs,
                "relevant": list(relevant),
                "recall": round(recall, 3),
                "precision": round(precision, 3),
                "rr": round(rr, 3),
                "coverage": coverage,
            }
        )

    n = len(dataset["questions"]) or 1
    return EvalReport(
        recall_at_k=round(sum(recalls) / n, 3),
        precision_at_k=round(sum(precisions) / n, 3),
        mrr=round(sum(rrs) / n, 3),
        answer_coverage=round(sum(coverages) / n, 3),
        per_question=rows,
    )
