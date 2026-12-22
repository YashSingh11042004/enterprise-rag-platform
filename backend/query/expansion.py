"""Multi-query generation: paraphrases of a query for recall-oriented retrieval.

Variants are produced in a fixed priority order and then de-duplicated and capped:

1. The original query, always first.
2. Synonym substitutions, one content word at a time, taken from the configured map.
3. Abbreviation rewrites in both directions ("kpi" -> "key performance indicator" and the
   reverse).
4. Term variants: the singular or plural form of each content word, except the first word
   of the query and words that follow an auxiliary or pronoun, which are usually verbs.

Deduplication compares token sequences, so "Policy  Rules" and "policy rules" count as one
query. The output never exceeds ``ExpansionConfig.max_queries``.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from query.lexicon import ABBREVIATIONS, SYNONYMS, STOPWORDS
from query.normalize import expand_abbreviations, fold_unicode, tokenize

logger = logging.getLogger(__name__)

_VOWELS = frozenset("aeiou")

# A word right after one of these is usually a verb ("do I request", "to explain"), so a
# plural or singular swap would produce nonsense. Term variants skip such words, and they
# also skip the first word of a query, which is often an imperative verb ("Summarize ...").
_VERB_CONTEXT = frozenset(
    {
        "do", "does", "did", "to", "can", "could", "will", "would", "should", "must",
        "may", "might", "i", "we", "you", "they", "he", "she", "it", "please",
    }
)


@dataclass(frozen=True)
class ExpansionConfig:
    """Tuning knobs for :func:`expand_query`.

    ``synonyms`` may be replaced with a domain-specific table. ``max_synonyms_per_term``
    limits how many alternatives a single word can contribute, so one common word cannot
    crowd out the other variant kinds.
    """

    synonyms: Mapping[str, Sequence[str]] = field(default_factory=lambda: SYNONYMS)
    max_queries: int = 5
    max_synonyms_per_term: int = 2
    include_term_variants: bool = True
    include_abbreviation_forms: bool = True

    def __post_init__(self) -> None:
        if self.max_queries < 1:
            raise ValueError("max_queries must be at least 1")
        if self.max_synonyms_per_term < 0:
            raise ValueError("max_synonyms_per_term must not be negative")


def plural_of(word: str) -> str:
    """Regular English plural of ``word``. Not exhaustive, but correct for common nouns."""
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    if word.endswith("y") and len(word) > 1 and word[-2] not in _VOWELS:
        return word[:-1] + "ies"
    return word + "s"


def singular_of(word: str) -> str | None:
    """Best-effort singular form of ``word``, or ``None`` when the word does not look plural."""
    if len(word) <= 3 or word.endswith("ss") or not word.endswith("s"):
        return None
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    return word[:-1]


def term_variants(term: str) -> list[str]:
    """Other grammatical number of ``term``: singular for plurals, plural otherwise."""
    lowered = term.lower()
    if not lowered.isalpha() or lowered in STOPWORDS or len(lowered) < 3:
        return []
    singular = singular_of(lowered)
    if singular is not None:
        return [singular]
    return [plural_of(lowered)]


def _replace_token(tokens: Sequence[str], position: int, replacement: str) -> str:
    rebuilt = list(tokens)
    rebuilt[position] = replacement
    return " ".join(rebuilt)


def _abbreviation_forms(lowered: str) -> list[str]:
    """Rewrites of ``lowered`` in both abbreviation directions, one candidate per direction."""
    forms: list[str] = []
    expanded, applied = expand_abbreviations(lowered, ABBREVIATIONS)
    if applied and expanded != lowered:
        forms.append(expanded)
    for abbreviation, phrase in ABBREVIATIONS.items():
        if not re.fullmatch(r"[a-z]+", abbreviation):
            continue
        pattern = re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")
        if pattern.search(lowered):
            contracted = pattern.sub(abbreviation, lowered)
            if contracted != lowered:
                forms.append(contracted)
    return forms


def expand_query(query: str, config: ExpansionConfig | None = None) -> list[str]:
    """Return up to ``config.max_queries`` query variants, original first.

    Raises ``ValueError`` for a blank query. Variants are returned in lower case with the
    tokenizer's normalization applied, except the original, which is returned unchanged
    apart from whitespace collapsing.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-blank string")
    settings = config or ExpansionConfig()

    original = " ".join(query.split())
    lowered = fold_unicode(query).lower()
    tokens = tokenize(lowered)
    if not tokens:
        return [original]

    candidates: list[str] = [original]
    for position, token in enumerate(tokens):
        if token in STOPWORDS:
            continue
        for synonym in list(settings.synonyms.get(token, ()))[: settings.max_synonyms_per_term]:
            candidates.append(_replace_token(tokens, position, synonym.lower()))

    if settings.include_abbreviation_forms:
        candidates.extend(_abbreviation_forms(" ".join(tokens)))

    if settings.include_term_variants:
        for position, token in enumerate(tokens):
            if position == 0 or tokens[position - 1] in _VERB_CONTEXT:
                continue
            for variant in term_variants(token):
                candidates.append(_replace_token(tokens, position, variant))

    results: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for index, candidate in enumerate(candidates):
        key = tuple(tokenize(candidate))
        if not key or key in seen:
            continue
        seen.add(key)
        results.append(original if index == 0 else " ".join(key))
        if len(results) == settings.max_queries:
            break
    logger.debug("expanded %r into %d variants", query, len(results))
    return results
