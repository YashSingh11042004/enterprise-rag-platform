"""Query planning: one call that turns a raw question into everything retrieval needs.

A :class:`QueryPlan` bundles the normalized question, its intent, and one
:class:`SubQueryPlan` per self-contained sub-question. Each sub-question carries its own
intent and its own expansion variants, so a compound question such as "What is the refund
window and how do I request one?" is retrieved as two focused searches. The variants of all
sub-questions can be merged with :func:`reciprocal_rank_fusion`.

The intent of the whole question is used for a single-part question. For a compound
question, each part is classified separately, because the parts often differ in type.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from query.decompose import DEFAULT_MAX_PARTS, DEFAULT_MIN_WORDS, decompose_question
from query.edit_distance import Vocabulary
from query.expansion import ExpansionConfig, expand_query
from query.intent import IntentResult, classify_intent
from query.normalize import NormalizedQuery, normalize_query

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubQueryPlan:
    """Retrieval plan for one self-contained sub-question."""

    text: str
    index: int
    intent: IntentResult
    variants: tuple[str, ...]
    depends_on_context: bool


@dataclass(frozen=True)
class QueryPlan:
    """Everything needed to retrieve for one user question."""

    original: str
    normalized: NormalizedQuery
    intent: IntentResult
    sub_queries: tuple[SubQueryPlan, ...]
    truncated: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_compound(self) -> bool:
        """True when the question was split into more than one sub-question."""
        return len(self.sub_queries) > 1

    def retrieval_queries(self, limit: int | None = None) -> list[str]:
        """Unique query strings across all sub-questions, in plan order.

        Each sub-question contributes its original text first, followed by its variants. When
        ``limit`` is given the list is cut to that many strings.
        """
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1 when given")
        seen: set[tuple[str, ...]] = set()
        ordered: list[str] = []
        for sub in self.sub_queries:
            for variant in (sub.text, *sub.variants):
                key = tuple(variant.lower().split())
                if key in seen:
                    continue
                seen.add(key)
                ordered.append(variant)
                if limit is not None and len(ordered) == limit:
                    return ordered
        return ordered


def build_query_plan(
    question: str,
    *,
    vocabulary: Vocabulary | None = None,
    expansion: ExpansionConfig | None = None,
    min_words: int = DEFAULT_MIN_WORDS,
    max_parts: int = DEFAULT_MAX_PARTS,
) -> QueryPlan:
    """Plan retrieval for ``question``.

    Raises ``ValueError`` for a blank question. Decomposition notes are recorded in
    ``notes`` so that a caller can log why a question was or was not split.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-blank string")

    normalized = normalize_query(question, vocabulary=vocabulary)
    whole_intent = classify_intent(question)
    decomposition = decompose_question(question, min_words=min_words, max_parts=max_parts)

    notes: list[str] = []
    if decomposition.truncated:
        notes.append(f"decomposition truncated to {max_parts} parts")
    if decomposition.is_compound:
        notes.append(f"split into {len(decomposition.parts)} sub-questions")
    elif any(part.depends_on_context for part in decomposition.parts):
        notes.append("question contains a pronoun that may need conversation context")

    sub_queries: list[SubQueryPlan] = []
    for part in decomposition.parts:
        part_intent = classify_intent(part.text) if decomposition.is_compound else whole_intent
        sub_queries.append(
            SubQueryPlan(
                text=part.text,
                index=part.index,
                intent=part_intent,
                variants=tuple(expand_query(part.text, expansion)),
                depends_on_context=part.depends_on_context,
            )
        )

    logger.debug("planned %d sub-queries for %r", len(sub_queries), question)
    return QueryPlan(
        original=question,
        normalized=normalized,
        intent=whole_intent,
        sub_queries=tuple(sub_queries),
        truncated=decomposition.truncated,
        notes=tuple(notes),
    )
