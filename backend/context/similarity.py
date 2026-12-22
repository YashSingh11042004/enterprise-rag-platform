"""Sparse term-vector similarity used for diversity-aware context selection.

Text is reduced to lower-cased word tokens. Stopwords are dropped by default so that two
chunks are not considered similar merely because they both contain "the" and "of". Light
suffix stripping conflates singular and plural forms, so "policy" and "policies" count as
the same term.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping

from query.lexicon import STOPWORDS

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lower-cased word tokens of ``text``, in order."""
    return _WORD_RE.findall(text.lower())


def term_counts(text: str, *, drop_stopwords: bool = True) -> Counter[str]:
    """Stemmed term frequencies for ``text``."""
    tokens = words(text)
    if drop_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    return Counter(_stem(token) for token in tokens)


def cosine_similarity(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    """Cosine similarity of two sparse vectors, in ``[0, 1]`` for non-negative weights.

    Returns ``0.0`` when either vector is empty or all-zero, so an empty chunk never looks
    like a duplicate of anything.
    """
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(weight * large.get(term, 0.0) for term, weight in small.items())
    norm_a = math.sqrt(sum(weight * weight for weight in a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, dot / (norm_a * norm_b))
