"""Query normalization: unicode folding, case, abbreviations, stopwords and typo correction.

The pipeline runs in a fixed order so that its output is predictable:

1. NFKC unicode folding, typographic punctuation folding and removal of zero-width and
   control characters.
2. Optional accent stripping (off by default, because accents are meaningful in many
   languages).
3. Lower-casing and abbreviation expansion ("kpi" -> "key performance indicator").
4. Tokenization, with possessive "'s" removed.
5. Typo correction of content words against a vocabulary, using a bounded edit distance.
6. Stopword bookkeeping. Stopwords are removed from ``content_terms`` and from ``text``
   only when ``remove_stopwords`` is requested. Negations are never stopwords.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from query.edit_distance import Vocabulary, edit_distance
from query.lexicon import ABBREVIATIONS, CHARACTER_FOLDS, STOPWORDS

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_ZERO_WIDTH_RE = re.compile("[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES_RE = re.compile(r"\s+")
_POSSESSIVE_RE = re.compile(r"'s$")


@dataclass(frozen=True)
class Correction:
    """A typo fix applied to one token."""

    original: str
    corrected: str
    distance: int


@dataclass(frozen=True)
class NormalizedQuery:
    """Result of :func:`normalize_query`.

    ``tokens`` holds the tokens used for retrieval (stopwords included unless they were
    removed), ``content_terms`` holds the non-stopword tokens, and ``expansions`` and
    ``corrections`` record every rewrite so that a caller can show them to a user.
    """

    original: str
    text: str
    tokens: tuple[str, ...]
    content_terms: tuple[str, ...]
    expansions: tuple[tuple[str, str], ...] = ()
    corrections: tuple[Correction, ...] = ()

    @property
    def is_empty(self) -> bool:
        """True when the query contains no word characters at all."""
        return not self.tokens


def fold_unicode(text: str) -> str:
    """Apply NFKC, fold typographic punctuation, drop invisible characters and collapse spaces."""
    folded = unicodedata.normalize("NFKC", text)
    for source, target in CHARACTER_FOLDS.items():
        folded = folded.replace(source, target)
    folded = _ZERO_WIDTH_RE.sub("", folded)
    folded = _CONTROL_RE.sub(" ", folded)
    return _SPACES_RE.sub(" ", folded).strip()


def strip_accents(text: str) -> str:
    """Remove combining accent marks after canonical decomposition ("cafe\\u0301" -> "cafe")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens. Internal apostrophes are kept and a trailing possessive 's is dropped."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        token = _POSSESSIVE_RE.sub("", raw)
        if token:
            tokens.append(token)
    return tokens


def expand_abbreviations(
    text: str,
    table: Mapping[str, str] = ABBREVIATIONS,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Replace abbreviations in lower-cased ``text`` and report which ones fired.

    Longer keys are applied first so that a multi-character key is never partially rewritten
    by a shorter one. A key only matches when it is not glued to a word character on either
    side, so "api" does not match inside "therapist".
    """
    applied: list[tuple[str, str]] = []
    result = text
    for key in sorted(table, key=len, reverse=True):
        pattern = re.compile(r"(?<!\w)" + re.escape(key) + r"(?!\w)")
        if pattern.search(result):
            result = pattern.sub(table[key], result)
            applied.append((key, table[key]))
    return result, tuple(applied)


def correct_typos(
    tokens: list[str],
    vocabulary: Vocabulary,
    protected: frozenset[str] = frozenset(),
) -> tuple[list[str], tuple[Correction, ...]]:
    """Correct misspelled content tokens against ``vocabulary``.

    A token is left alone when it is already known, is a stopword, contains a digit, is
    listed in ``protected``, or is too short to correct safely. Everything else gets the
    single best candidate within the length-dependent bound.
    """
    corrected: list[str] = []
    fixes: list[Correction] = []
    for token in tokens:
        if (
            token in vocabulary
            or token in protected
            or token in STOPWORDS
            or any(ch.isdigit() for ch in token)
        ):
            corrected.append(token)
            continue
        best = vocabulary.best(token)
        if best is None:
            corrected.append(token)
            continue
        distance = edit_distance(token, best, transpositions=True)
        corrected.append(best)
        fixes.append(Correction(token, best, distance))
        logger.debug("typo correction: %r -> %r (distance %d)", token, best, distance)
    return corrected, tuple(fixes)


def normalize_query(
    query: str,
    *,
    vocabulary: Vocabulary | None = None,
    expand_abbreviation_terms: bool = True,
    remove_stopwords: bool = False,
    strip_accent_marks: bool = False,
    abbreviations: Mapping[str, str] | None = None,
) -> NormalizedQuery:
    """Normalize a user query for retrieval.

    Words introduced by an abbreviation expansion are protected from typo correction, so
    that an expansion such as "retrieval augmented generation" is never "corrected" against
    an unrelated vocabulary entry.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    folded = fold_unicode(query)
    if strip_accent_marks:
        folded = strip_accents(folded)
    lowered = folded.lower()

    expansions: tuple[tuple[str, str], ...] = ()
    protected: set[str] = set()
    if expand_abbreviation_terms:
        lowered, expansions = expand_abbreviations(lowered, abbreviations or ABBREVIATIONS)
        for _, expansion in expansions:
            protected.update(tokenize(expansion))

    tokens = tokenize(lowered)
    corrections: tuple[Correction, ...] = ()
    if vocabulary is not None and tokens:
        tokens, corrections = correct_typos(tokens, vocabulary, frozenset(protected))

    content = tuple(token for token in tokens if token not in STOPWORDS)
    kept = tuple(content) if remove_stopwords else tuple(tokens)
    return NormalizedQuery(
        original=query,
        text=" ".join(kept),
        tokens=kept,
        content_terms=content,
        expansions=expansions,
        corrections=corrections,
    )
