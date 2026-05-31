"""Grounded answering: retrieve, decide whether there is *enough* evidence to
answer, and if so synthesize an answer that cites its sources. If grounding is
weak, abstain rather than guess.

In regulated professional domains (clinical, legal, tax, compliance) a confident
wrong answer is far worse than "I don't have enough to answer." This module makes
that an explicit, tunable policy rather than an emergent behavior, and returns
the citations so a reviewer can verify every claim against source content.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .providers.base import LLMProvider, Message
from .retrieval import HybridStore

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "is", "are", "what", "how", "do", "does", "of", "to", "in",
    "for", "and", "or", "on", "with", "can", "i", "my", "be", "should", "when",
    "which", "that", "this", "it", "you", "your", "me",
}


@dataclass
class Citation:
    marker: str
    doc_id: str
    snippet: str
    score: float


@dataclass
class GroundedAnswer:
    query: str
    grounded: bool
    confidence: float
    answer: str
    citations: list[Citation] = field(default_factory=list)
    faithfulness: "FaithfulnessReport | None" = None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "grounded": self.grounded,
            "confidence": round(self.confidence, 3),
            "answer": self.answer,
            "citations": [
                {"marker": c.marker, "doc_id": c.doc_id, "snippet": c.snippet, "score": c.score}
                for c in self.citations
            ],
            "faithfulness": self.faithfulness.to_dict() if self.faithfulness else None,
        }


@dataclass
class SentenceVerdict:
    sentence: str
    supported: bool


@dataclass
class FaithfulnessReport:
    score: float  # fraction of answer sentences supported by the cited sources
    verdicts: list[SentenceVerdict] = field(default_factory=list)

    @property
    def all_supported(self) -> bool:
        return all(v.supported for v in self.verdicts) if self.verdicts else True

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "all_supported": self.all_supported,
            "verdicts": [{"sentence": v.sentence, "supported": v.supported} for v in self.verdicts],
        }


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_MARKER = re.compile(r"\[\d+\]")


def _sentences(text: str) -> list[str]:
    raw = _SENT_SPLIT.split(_MARKER.sub("", text).strip())
    return [s.strip() for s in raw if len(s.strip()) > 3]


def check_faithfulness(
    provider: LLMProvider, answer: str, citations: list[Citation]
) -> FaithfulnessReport:
    """LLM-as-judge faithfulness: ask a model to label every answer sentence
    SUPPORTED or UNSUPPORTED against the cited sources. The score is the fraction
    of sentences that are grounded. A separate, stronger judge model should be
    used in production to reduce self-preference bias; the mock simulates a
    sensible grader offline so the check runs without keys.
    """
    sentences = _sentences(answer)
    if not sentences or not citations:
        return FaithfulnessReport(score=1.0 if not sentences else 0.0)

    sources = "\n".join(f"{c.marker} {c.snippet}" for c in citations)
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    prompt = (
        "You are a faithfulness grader. For each numbered sentence decide whether "
        "it is fully supported by the sources. Reply with one line per sentence in "
        "the form '<n>: SUPPORTED' or '<n>: UNSUPPORTED'.\n\n"
        f"Sources:\n{sources}\n\nSentences:\n{numbered}"
    )
    resp = provider.complete([Message("user", prompt)], temperature=0.0)

    labels: dict[int, bool] = {}
    for line in resp.text.splitlines():
        m = re.match(r"\s*(\d+)\s*[:.\)]\s*(SUPPORTED|UNSUPPORTED)", line, re.I)
        if m:
            labels[int(m.group(1))] = m.group(2).upper() == "SUPPORTED"

    verdicts = [
        SentenceVerdict(sentence=s, supported=labels.get(i + 1, False))
        for i, s in enumerate(sentences)
    ]
    score = sum(v.supported for v in verdicts) / len(verdicts)
    return FaithfulnessReport(score=score, verdicts=verdicts)


def _content_terms(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def grounding_confidence(query: str, passages: list[str]) -> float:
    """Fraction of the query's content terms that appear in the retrieved
    passages. A lexical signal, which is honest for the offline demo (the mock
    embedder is not semantic); in production you would blend this with reranker
    scores and/or an LLM faithfulness check."""
    q = _content_terms(query)
    if not q:
        return 0.0
    corpus = _content_terms(" ".join(passages))
    return len(q & corpus) / len(q)


ABSTAIN = (
    "I don't have sufficient grounded evidence in the available sources to answer "
    "this safely. Rather than guess, I'm abstaining - please consult a qualified "
    "professional or expand the knowledge base."
)


def answer_with_citations(
    provider: LLMProvider,
    store: HybridStore,
    query: str,
    k: int = 4,
    min_confidence: float = 0.3,
) -> GroundedAnswer:
    hits = store.search(query, k=k, rerank=True)
    passages = [h.chunk.text for h in hits]
    conf = grounding_confidence(query, passages)

    if not hits or conf < min_confidence:
        return GroundedAnswer(query, grounded=False, confidence=conf, answer=ABSTAIN)

    citations = [
        Citation(marker=f"[{i + 1}]", doc_id=h.chunk.doc_id, snippet=h.chunk.text, score=h.score)
        for i, h in enumerate(hits)
    ]
    context = "\n".join(f"{c.marker} ({c.doc_id}) {c.snippet}" for c in citations)
    prompt = (
        "Answer the question using ONLY the sources below. Cite each claim with "
        "its bracketed marker, e.g. [1]. If the sources do not cover it, say so.\n\n"
        f"Sources:\n{context}\n\nQuestion: {query}"
    )
    resp = provider.complete([Message("user", prompt)], temperature=0.0)
    answer = resp.text.strip() or (
        f"Based on the retrieved sources: {passages[0]} {citations[0].marker}"
    )
    report = check_faithfulness(provider, answer, citations)
    return GroundedAnswer(
        query, grounded=True, confidence=conf, answer=answer,
        citations=citations, faithfulness=report,
    )
