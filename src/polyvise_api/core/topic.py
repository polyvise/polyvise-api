"""Topic classification, resolution framing and safety notices (`src/debate/topic.ts`)."""

from __future__ import annotations

import re

from .types import HighStakesNotice, TopicKind

# JavaScript regexes without the `u` flag treat \b and \w as ASCII-only.
A = re.ASCII

_policy_terms = [
    "ban",
    "law",
    "regulate",
    "require",
    "policy",
    "government",
    "tax",
    "mandate",
    "cities",
    "schools",
    "public",
]
_value_terms = ["ethical", "moral", "right", "wrong", "fair", "justice", "good", "bad", "better"]
_decision_terms = ["should i", "should we", "my company", "our team", "choose", "adopt", "buy", "switch"]
_comparison_terms = [" vs ", " versus ", "compared with", "compare", "between"]
_empirical_terms = ["is it true", "does", "will", "can", "cause", "evidence", "effective"]
_comparative_question = re.compile(r"\bis\b.+\b(more|less|better|worse|greater|stronger|weaker)\b.+\bthan\b", A)
_evidence_question = re.compile(r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b", A)
_evidence_question_i = re.compile(r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b", A | re.I)


def classify_topic(subject: str, context: str | None = "") -> TopicKind:
    text = f"{subject} {context or ''}".lower()

    if any(term in text for term in _comparison_terms) or _comparative_question.search(text):
        return "comparison"
    if any(term in text for term in _decision_terms):
        return "decision"
    if any(term in text for term in _policy_terms):
        return "policy"
    if any(term in text for term in _value_terms):
        return "value"
    if _evidence_question.search(subject.strip().lower()):
        return "empirical"
    if any(term in text for term in _empirical_terms):
        return "empirical"
    return "decision" if subject.strip().endswith("?") else "value"


def _capitalize(value: str) -> str:
    return value[:1].upper() + value[1:]


def frame_resolution(subject: str, topic_kind: TopicKind) -> str:
    clean = re.sub(r"^resolved:\s*", "", subject.strip(), flags=re.I)
    clean = re.sub(r"\s+", " ", clean)
    clean = re.sub(r"[.?!]+$", "", clean)
    lower = clean.lower()

    if lower.startswith("should "):
        return f"{_capitalize(clean)}?"

    if topic_kind == "comparison" and lower.startswith("is "):
        declarative = re.sub(
            r"^is\s+(.+?)\s+(more|less|better|worse|greater|stronger|weaker)\s+(.+)\s+than\s+(.+)$",
            r"\1 is \2 \3 than \4",
            clean,
            flags=re.I,
        )
        declarative = re.sub(r"^is\s+", "", declarative, flags=re.I)
        return f"{_capitalize(declarative)}."

    if topic_kind == "comparison":
        return f"The better choice is {clean}."

    if topic_kind == "empirical":
        if _evidence_question_i.search(clean):
            return f"{_capitalize(clean)}?"
        return f"The available evidence supports the claim that {clean}."

    if topic_kind == "value":
        return f"{clean} is defensible when judged against practical and ethical tradeoffs."

    return f"Decision-makers should pursue {clean}."


def detect_high_stakes(subject: str, context: str | None = "") -> HighStakesNotice | None:
    text = f"{subject} {context or ''}".lower()

    if re.search(
        r"(diagnos|medicine|medical|therapy|therapist|surgery|symptom|cancer|drug|dose|suicide|self-harm)", text
    ):
        return HighStakesNotice(
            category="medical",
            message="This is not medical advice. Consult a qualified clinician for health decisions.",
        )
    if re.search(r"(lawsuit|lawyer|legal|contract|criminal|immigration|divorce|custody|compliance)", text):
        return HighStakesNotice(
            category="legal",
            message="This is not legal advice. Consult a qualified attorney for legal decisions.",
        )
    if re.search(r"(invest|portfolio|stock|tax|retirement|loan|mortgage|insurance|financial)", text):
        return HighStakesNotice(
            category="financial",
            message="This is not financial advice. Consult a qualified professional before acting.",
        )
    if re.search(r"(weapon|violence|hazard|emergency|danger|explosive|security incident)", text):
        return HighStakesNotice(
            category="safety",
            message=(
                "This is not a substitute for emergency or safety guidance. "
                "Do not use this output for dangerous or emergency decisions."
            ),
        )
    return None
