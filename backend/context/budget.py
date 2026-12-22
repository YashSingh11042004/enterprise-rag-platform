"""Token budget accounting for a single model call.

A model call has a fixed window. Part of it is reserved for the system prompt and the
question, and part for the answer. :class:`ContextBudget` computes what is left for retrieved
context. :func:`split_budget` then divides that remainder across several sub-questions, so a
compound question does not let its first part consume everything.

The split uses the largest remainder method. Shares are whole numbers and always sum to the
amount being divided, so no token is lost or invented by rounding.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

from context.tokens import estimate_tokens

logger = logging.getLogger(__name__)

DEFAULT_MINIMUM_SHARE = 64


@dataclass(frozen=True)
class ContextBudget:
    """The token window of one call and the parts of it that are not available for context."""

    total_tokens: int
    reserved_for_answer: int = 1024
    reserved_for_prompt: int = 512

    def __post_init__(self) -> None:
        if self.total_tokens <= 0:
            raise ValueError("total_tokens must be positive")
        if self.reserved_for_answer < 0 or self.reserved_for_prompt < 0:
            raise ValueError("reserved token counts must not be negative")
        if self.available <= 0:
            raise ValueError("reservations leave no room for context")

    @property
    def available(self) -> int:
        """Tokens left for retrieved context."""
        return self.total_tokens - self.reserved_for_answer - self.reserved_for_prompt

    def reserve_for_question(self, question: str) -> ContextBudget:
        """A budget with the question's estimated tokens added to the prompt reservation."""
        extra = estimate_tokens(question, mode="prose")
        return ContextBudget(
            total_tokens=self.total_tokens,
            reserved_for_answer=self.reserved_for_answer,
            reserved_for_prompt=self.reserved_for_prompt + extra,
        )


def split_budget(
    weights: Sequence[float],
    available: int,
    *,
    minimum: int = 0,
) -> list[int]:
    """Divide ``available`` tokens across items in proportion to ``weights``.

    Every item first receives ``minimum`` tokens, if ``minimum * len(weights)`` fits in
    ``available``; otherwise the minimum is dropped. The rest is shared by weight. When all
    weights are zero, the items share equally. The returned shares always sum to
    ``available``.
    """
    if available < 0:
        raise ValueError("available must not be negative")
    if minimum < 0:
        raise ValueError("minimum must not be negative")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must not be negative")
    count = len(weights)
    if count == 0:
        return []

    floor = minimum if minimum * count <= available else 0
    remaining = available - floor * count
    effective = list(weights)
    total_weight = sum(effective)
    if total_weight == 0:
        effective = [1.0] * count
        total_weight = float(count)

    raw = [remaining * weight / total_weight for weight in effective]
    base = [math.floor(value) for value in raw]
    leftover = remaining - sum(base)
    by_remainder = sorted(range(count), key=lambda i: (-(raw[i] - base[i]), i))
    for i in by_remainder[:leftover]:
        base[i] += 1
    shares = [floor + extra for extra in base]
    logger.debug("split %d tokens across %d items: %s", available, count, shares)
    return shares


def per_question_budgets(
    questions: Sequence[str],
    budget: ContextBudget,
    *,
    minimum: int = DEFAULT_MINIMUM_SHARE,
) -> list[int]:
    """Context tokens for each question, weighted by the estimated length of the question.

    A longer sub-question usually needs more supporting text, so it receives a larger share.
    The shares sum to ``budget.available``.
    """
    weights = [float(estimate_tokens(question, mode="prose")) for question in questions]
    return split_budget(weights, budget.available, minimum=minimum)
