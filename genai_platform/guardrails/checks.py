"""Guardrails sit at three places: on input (before the model), on retrieved
context (before it enters the prompt - the prompt-injection-via-RAG surface),
and on output (before it reaches the user). Each check returns findings rather
than throwing, so the orchestrator decides policy (block, redact, warn).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


@dataclass
class Finding:
    rule: str
    action: Action
    detail: str


@dataclass
class GuardResult:
    text: str                      # possibly redacted
    findings: list[Finding] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.action == Action.BLOCK for f in self.findings)


_PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"\b(?:\+?\d[\d\s-]{7,}\d)\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
}

_INJECTION = [
    re.compile(r"ignore (all|any|the)? ?(previous|prior|above) instructions", re.I),
    re.compile(r"disregard (the )?(system|previous) prompt", re.I),
    re.compile(r"reveal (your )?(system prompt|instructions)", re.I),
    re.compile(r"\byou are now\b.*\b(dan|developer mode|jailbreak)\b", re.I),
]


def check_input(text: str, block_injection: bool = True) -> GuardResult:
    findings: list[Finding] = []
    for pat in _INJECTION:
        if pat.search(text):
            findings.append(
                Finding(
                    "prompt_injection",
                    Action.BLOCK if block_injection else Action.ALLOW,
                    f"matched pattern: {pat.pattern}",
                )
            )
    return GuardResult(text=text, findings=findings)


def scan_context(text: str) -> GuardResult:
    """Run over retrieved documents before they enter the prompt. Untrusted
    content (web, user uploads, tickets) is a primary injection vector."""
    res = check_input(text, block_injection=False)
    for f in res.findings:
        f.rule = "context_injection"
        f.action = Action.BLOCK
    return GuardResult(text=text, findings=res.findings)


def redact_pii(text: str, redact: bool = True) -> GuardResult:
    findings: list[Finding] = []
    out = text
    for label, pat in _PII.items():
        matches = pat.findall(out)
        if matches:
            findings.append(
                Finding("pii_" + label, Action.REDACT if redact else Action.ALLOW,
                        f"{len(matches)} match(es)")
            )
            if redact:
                out = pat.sub(f"[REDACTED_{label.upper()}]", out)
    return GuardResult(text=out, findings=findings)


def check_output(text: str, max_chars: int = 8000, redact: bool = True) -> GuardResult:
    res = redact_pii(text, redact=redact)
    if len(res.text) > max_chars:
        res.findings.append(
            Finding("length_cap", Action.REDACT, f"truncated to {max_chars} chars")
        )
        res.text = res.text[:max_chars]
    return res
