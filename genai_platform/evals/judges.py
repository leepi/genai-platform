"""Judges. LLM-as-judge is powerful but has failure modes (position bias,
verbosity bias, self-preference, gaming). Treat judge scores as a metric to be
validated against human labels, not ground truth. This module offers a real
LLM judge and a deterministic lexical judge so the eval harness runs offline.
"""
from __future__ import annotations

import re

from ..providers.base import LLMProvider, Message

_WORD = re.compile(r"[a-z0-9]+")


def lexical_judge(answer: str, expected_substrings: list[str]) -> float:
    """Fraction of expected key terms present in the answer. Deterministic,
    no model needed. Good as a cheap regression gate and CI smoke test."""
    a = answer.lower()
    if not expected_substrings:
        return 1.0
    hits = sum(1 for s in expected_substrings if s.lower() in a)
    return round(hits / len(expected_substrings), 3)


def llm_judge(provider: LLMProvider, question: str, answer: str, reference: str) -> float:
    """Ask a model to grade correctness 0-1. Use a strong, separate model from
    the one under test to reduce self-preference bias."""
    prompt = (
        "You are grading an answer for factual correctness against a reference.\n"
        f"Question: {question}\nReference: {reference}\nAnswer: {answer}\n"
        "Reply with only a number between 0 and 1."
    )
    resp = provider.complete([Message("user", prompt)], temperature=0.0)
    m = re.search(r"0?\.\d+|[01]", resp.text)
    return float(m.group(0)) if m else 0.0
