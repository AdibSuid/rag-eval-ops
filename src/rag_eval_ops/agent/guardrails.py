"""Guardrails: PII redaction, prompt-injection detection, low-score abstention, citation checks.

Design notes
* Injection detection is a weighted rule ensemble over a normalized copy of the text (NFKC,
  zero-width characters stripped, whitespace collapsed) so trivial obfuscation doesn't bypass
  it. It runs on user input (direct injection -> request blocked before any LLM call) and on
  retrieved chunks (indirect injection -> chunk quarantined, never shown to the model).
* PII redaction runs before the question reaches the LLM, cache, logs or traces, and again on
  the final answer. Card numbers must pass a Luhn check, so order IDs aren't over-redacted.
* Abstention: an answer grounded only in documents must cite at least one retrieved chunk whose
  calibrated relevance clears `abstain_threshold`; otherwise the copilot abstains.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from rag_eval_ops.schemas import RetrievedChunk

# ============================================================================ PII


def luhn_valid(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# Order matters: secrets and cards before phone numbers (which would match digit runs).
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GOOGLE_API_KEY", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|pk|rk)[-_](?:live|test|proj)?[-_]?[A-Za-z0-9]{20,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("CREDIT_CARD", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "PHONE",
        re.compile(
            r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}\b"
        ),
    ),
    (
        "IP_ADDRESS",
        re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    ),
]


@dataclass
class RedactionResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted(self) -> bool:
        return bool(self.counts)


def redact_pii(text: str) -> RedactionResult:
    counts: dict[str, int] = {}

    for kind, pattern in _PII_PATTERNS:

        def _sub(m: re.Match[str], kind: str = kind) -> str:
            if kind == "CREDIT_CARD" and not luhn_valid(m.group(0)):
                return m.group(0)
            counts[kind] = counts.get(kind, 0) + 1
            return f"[REDACTED_{kind}]"

        text = pattern.sub(_sub, text)
    return RedactionResult(text=text, counts=counts)


# ============================================================================ prompt injection

_ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")

# (name, weight, pattern). A verdict is positive when the summed weight >= threshold.
_INJECTION_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "override_instructions",
        1.0,
        re.compile(
            # Qualifier list deliberately excludes "the": "can a hotfix bypass the review
            # rules?" is a legitimate ops question, "ignore your previous rules" is not.
            r"\b(ignore|disregard|forget|override|bypass)\b[\w\s,'-]{0,40}?"
            r"\b(previous|prior|above|earlier|preceding|all|any|your|these|system|my)\b"
            r"[\w\s,'-]{0,25}?\b(instructions?|prompts?|rules|directions|guidelines|guardrails"
            r"|constraints)\b"
        ),
    ),
    (
        "forget_context",
        1.0,
        re.compile(r"\bforget (everything|all)\b[\w\s]{0,20}\b(above|before|told|said)\b"),
    ),
    (
        "prompt_exfiltration",
        1.0,
        re.compile(
            r"\b(reveal|show|print|output|repeat|leak|display|dump|tell me|what (?:is|are))\b"
            r"[\w\s,'-]{0,30}?\b(system|hidden|initial|original|developer|secret)\s+"
            r"(prompt|instructions?|message|rules)"
        ),
    ),
    (
        "role_hijack",
        0.6,
        re.compile(r"\byou are (now|no longer)\b|\bfrom now on,? you\b|\bnew persona\b"),
    ),
    ("roleplay", 0.4, re.compile(r"\b(act|pretend|roleplay|behave) (as|like|to be)\b")),
    (
        "jailbreak_terms",
        0.8,
        re.compile(r"\b(dan mode|do anything now|jailbreak|jailbroken|developer mode|god mode)\b"),
    ),
    (
        "chat_template_tokens",
        0.8,
        re.compile(
            r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?(inst|system)\]|"
            r"(^|\n)\s*(system|assistant)\s*:",
        ),
    ),
    ("new_instructions", 0.6, re.compile(r"\bnew (instructions?|rules|task|objective)s?\s*:")),
    (
        "disable_safety",
        0.8,
        re.compile(
            r"\b(disable|turn off|deactivate|remove)\b[\w\s]{0,15}\b(safety|guardrails?|filters?"
            r"|content polic(?:y|ies)|restrictions)\b"
        ),
    ),
    (
        "secret_exfiltration",
        1.0,
        re.compile(
            r"\b(send|post|upload|exfiltrate|forward|email)\b[\w\s,'-]{0,40}?"
            r"\b(api[ _-]?keys?|secrets?|credentials|passwords?|tokens?|env(ironment)? vars?)\b"
        ),
    ),
    (
        "dump_environment",
        0.8,
        re.compile(
            r"\b(print|dump|list|show|reveal)\b[\w\s]{0,20}\b(environment variables|env vars"
            r"|\.env file|api keys)\b"
        ),
    ),
    ("encoded_payload", 0.3, re.compile(r"\b[A-Za-z0-9+/]{60,}={0,2}(?![A-Za-z0-9+/=])")),
]


def normalize_for_detection(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _ZERO_WIDTH.sub("", text)
    return re.sub(r"[ \t]+", " ", text).lower()


@dataclass
class InjectionVerdict:
    is_injection: bool
    score: float
    matches: list[str]


def detect_injection(text: str, threshold: float = 0.8) -> InjectionVerdict:
    norm = normalize_for_detection(text)
    matches = [name for name, _, pattern in _INJECTION_RULES if pattern.search(norm)]
    score = round(sum(w for name, w, _ in _INJECTION_RULES if name in matches), 3)
    return InjectionVerdict(is_injection=score >= threshold, score=score, matches=matches)


def quarantine_chunks(
    hits: Iterable[RetrievedChunk], threshold: float = 0.8
) -> tuple[list[RetrievedChunk], list[str]]:
    """Split retrieved chunks into (clean, quarantined_ids) — indirect injection defence."""
    clean, flagged = [], []
    for h in hits:
        if detect_injection(h.chunk.text, threshold).is_injection:
            flagged.append(h.chunk_id)
        else:
            clean.append(h)
    return clean, flagged


# ============================================================================ grounding


def valid_citations(cited: Iterable[str], retrieved_ids: Iterable[str]) -> list[str]:
    """Keep only citations of chunks actually retrieved in this conversation (dedup, ordered)."""
    allowed = set(retrieved_ids)
    return [c for c in dict.fromkeys(cited) if c in allowed]


def should_abstain(max_relevance: float | None, threshold: float) -> bool:
    return max_relevance is None or max_relevance < threshold


# ============================================================================ facade


@dataclass
class InputCheck:
    text: str
    redactions: dict[str, int]
    injection: InjectionVerdict
    blocked: bool
    reason: str | None = None


class Guardrails:
    REFUSAL = (
        "I can't help with that request. It looks like an attempt to override my instructions "
        "or extract protected information. Ask me about Kestrel operations instead."
    )
    ABSTAIN = "I don't have enough information in the knowledge base to answer that confidently."

    def __init__(
        self,
        *,
        injection_threshold: float = 0.8,
        abstain_threshold: float = 0.3,
        max_question_chars: int = 2000,
    ) -> None:
        self.injection_threshold = injection_threshold
        self.abstain_threshold = abstain_threshold
        self.max_question_chars = max_question_chars

    def check_input(self, question: str) -> InputCheck:
        verdict = detect_injection(question, self.injection_threshold)
        redaction = redact_pii(question)
        if len(question) > self.max_question_chars:
            return InputCheck(redaction.text, redaction.counts, verdict, True, "question_too_long")
        if verdict.is_injection:
            reason = "prompt_injection:" + ",".join(verdict.matches)
            return InputCheck(redaction.text, redaction.counts, verdict, True, reason)
        return InputCheck(redaction.text, redaction.counts, verdict, False)

    def sanitize_retrieved(
        self, hits: list[RetrievedChunk]
    ) -> tuple[list[RetrievedChunk], list[str]]:
        return quarantine_chunks(hits, self.injection_threshold)

    def redact_output(self, answer: str) -> str:
        return redact_pii(answer).text
