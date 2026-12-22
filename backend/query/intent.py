"""Rule-based intent classification for user questions.

Each rule is a regular expression with a weight. Every rule that matches adds its weight to
the score of its intent. The winning intent is the one with the highest total; ties are
broken by a fixed priority order so that the result never depends on dictionary ordering.

The result carries the strongest rule that fired for the winning intent and a human readable
explanation, so a caller can log or display why a question was routed a certain way.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

from query.normalize import fold_unicode

logger = logging.getLogger(__name__)


class Intent(str, Enum):
    """Coarse question types used to pick an answer strategy."""

    FACTOID = "factoid"
    LIST = "list"
    COMPARISON = "comparison"
    SUMMARY = "summary"
    PROCEDURE = "procedure"
    NUMERIC = "numeric"


# Used to break ties between intents with equal scores. Earlier entries win.
INTENT_PRIORITY: tuple[Intent, ...] = (
    Intent.COMPARISON,
    Intent.SUMMARY,
    Intent.PROCEDURE,
    Intent.NUMERIC,
    Intent.LIST,
    Intent.FACTOID,
)

DEFAULT_CONFIDENCE = 0.3


@dataclass(frozen=True)
class IntentRule:
    """A named pattern that votes for one intent with a fixed weight."""

    name: str
    intent: Intent
    pattern: re.Pattern[str]
    weight: int

    def __post_init__(self) -> None:
        if self.weight < 1:
            raise ValueError(f"rule {self.name!r} must have a positive weight")


def _rule(name: str, intent: Intent, pattern: str, weight: int) -> IntentRule:
    return IntentRule(name=name, intent=intent, pattern=re.compile(pattern, re.IGNORECASE), weight=weight)


RULES: tuple[IntentRule, ...] = (
    _rule(
        "comparison.versus",
        Intent.COMPARISON,
        r"\b(?:versus|vs)\b|\bcompar(?:e|es|ed|ing|ison)\b|\bdifferences? between\b"
        r"|\bbetter than\b|\bworse than\b|\bwhich is better\b",
        3,
    ),
    _rule(
        "comparison.differ",
        Intent.COMPARISON,
        r"\bhow (?:does|do|is|are) .{1,60}? (?:differ|compare)\b",
        3,
    ),
    _rule(
        "comparison.tradeoffs",
        Intent.COMPARISON,
        r"\bpros and cons\b|\badvantages and disadvantages\b|\btrade-?offs?\b",
        2,
    ),
    _rule(
        "summary.request",
        Intent.SUMMARY,
        r"\b(?:summari[sz]e|summary|summaries|overview|tl;?dr|key takeaways|main points|high[- ]level)\b",
        3,
    ),
    _rule(
        "summary.about",
        Intent.SUMMARY,
        r"\bwhat (?:is|are) (?:this|the) (?:document|report|paper|policy|contract|article|file) about\b",
        3,
    ),
    _rule(
        "procedure.how_to",
        Intent.PROCEDURE,
        r"\bhow (?:do|does|can|should|would|to)\b(?! (?:many|much))",
        3,
    ),
    _rule(
        "procedure.steps",
        Intent.PROCEDURE,
        r"\b(?:steps?|step[- ]by[- ]step|procedure|instructions?|walk me through|process for|process to)\b",
        3,
    ),
    _rule("numeric.quantity", Intent.NUMERIC, r"\bhow (?:many|much)\b", 3),
    _rule(
        "numeric.aggregate",
        Intent.NUMERIC,
        r"\b(?:average|mean|median|total|sum|percent(?:age)?|ratio|count of|number of)\b",
        2,
    ),
    _rule(
        "numeric.unit",
        Intent.NUMERIC,
        r"(?<![\w.])\d+(?:\.\d+)?\s*(?:%|(?:percent|usd|eur|gbp|inr|days?|hours?|minutes?|kg|km|mb|gb|ms|mph)\b)",
        2,
    ),
    _rule(
        "list.enumerate",
        Intent.LIST,
        r"\blist (?:all|the|of|every)\b|\benumerate\b|\bname all\b|\bgive me all\b",
        3,
    ),
    _rule(
        "list.what_are",
        Intent.LIST,
        r"\bwhat (?:are|were) (?:the|all|some)\b|\bwhich (?:are|were)\b|\btypes of\b|\bexamples of\b",
        2,
    ),
)


@dataclass(frozen=True)
class IntentResult:
    """Outcome of :func:`classify_intent`.

    ``rule`` is ``None`` when no rule fired and the factoid default was used.
    ``confidence`` is the winning intent's share of all votes, scaled down when the total
    weight is small, so a single weak rule never reports full confidence.
    """

    question: str
    intent: Intent
    rule: str | None
    matched_text: str | None
    confidence: float
    scores: Mapping[str, int] = field(default_factory=dict)
    fired_rules: tuple[str, ...] = ()
    explanation: str = ""


def classify_intent(question: str, rules: Sequence[IntentRule] = RULES) -> IntentResult:
    """Classify ``question`` into one :class:`Intent` and explain the decision.

    Raises ``ValueError`` for a blank question, because there is nothing to classify.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-blank string")

    text = fold_unicode(question)
    scores: dict[str, int] = {intent.value: 0 for intent in Intent}
    fired: list[tuple[IntentRule, str]] = []
    for rule in rules:
        match = rule.pattern.search(text)
        if match is None:
            continue
        scores[rule.intent.value] += rule.weight
        fired.append((rule, match.group(0)))

    if not fired:
        explanation = "No intent rule matched, so the factoid default was used."
        logger.debug("intent: %s", explanation)
        return IntentResult(
            question=question,
            intent=Intent.FACTOID,
            rule=None,
            matched_text=None,
            confidence=DEFAULT_CONFIDENCE,
            scores=scores,
            fired_rules=(),
            explanation=explanation,
        )

    winner = max(
        INTENT_PRIORITY,
        key=lambda intent: (scores[intent.value], -INTENT_PRIORITY.index(intent)),
    )
    winning_rules = [(rule, matched) for rule, matched in fired if rule.intent is winner]
    best_rule, best_match = max(winning_rules, key=lambda item: item[0].weight)

    total = sum(scores.values())
    share = scores[winner.value] / total
    magnitude = min(1.0, scores[winner.value] / 3)
    confidence = round(share * magnitude, 2)

    parts = [
        f"Rule '{best_rule.name}' matched '{best_match}' (weight {best_rule.weight}) "
        f"and selected intent '{winner.value}'."
    ]
    rivals = sorted(
        {rule.intent.value for rule, _ in fired if rule.intent is not winner},
    )
    if rivals:
        parts.append(f"Competing intents with votes: {', '.join(rivals)}.")
    explanation = " ".join(parts)
    logger.debug("intent: %s", explanation)

    return IntentResult(
        question=question,
        intent=winner,
        rule=best_rule.name,
        matched_text=best_match,
        confidence=confidence,
        scores=scores,
        fired_rules=tuple(rule.name for rule, _ in fired),
        explanation=explanation,
    )
