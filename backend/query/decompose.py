"""Split compound questions into self-contained sub-questions.

Splitting happens in three layers, applied in this order:

1. Question marks: "What is X? Who owns Y?" gives two segments.
2. Boundaries inside a segment, found by :data:`_BOUNDARY_RE`:

   * "and also" and semicolons split only when the right-hand side can stand alone,
     either because it already starts with a question word or auxiliary verb, or because
     the left-hand side starts with "what is" / "how does" and that frame can be copied
     onto the fragment ("What is the refund policy and also the shipping time?" becomes
     "What is the refund policy?" and "What is the shipping time?").
   * A plain "and" splits only when the right-hand side starts with a question word or
     auxiliary, so "Who is the CEO and the CFO?" is left whole.

3. Boundaries are ignored inside double quotes and inside brackets, so "rock and roll" in
   a quoted title never causes a split.

Every accepted sub-question must have at least ``min_words`` words. A split that would
create a fragment shorter than that is rejected.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from query.lexicon import AUXILIARY_WORDS, QUESTION_WORDS

logger = logging.getLogger(__name__)

PRONOUNS: frozenset[str] = frozenset(
    {"it", "its", "they", "them", "their", "this", "that", "these", "those", "he", "she", "his", "her"}
)
DEFAULT_MIN_WORDS = 3
DEFAULT_MAX_PARTS = 8

_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_QUESTION_SPLIT_RE = re.compile(r"(?<=\?)\s+")
_BOUNDARY_RE = re.compile(r",?\s+and also\s+|\s*;\s+|,?\s+and\s+", re.IGNORECASE)
_QUESTION_START_WORDS: frozenset[str] = QUESTION_WORDS | AUXILIARY_WORDS


@dataclass(frozen=True)
class SubQuestion:
    """One self-contained sub-question.

    ``split_on`` names the boundary that began this part: ``None`` for the first part,
    otherwise ``"question_mark"``, ``"and_also"``, ``"semicolon"`` or ``"conjunction"``.
    ``depends_on_context`` is set when the text contains a pronoun, which means it may need
    the conversation history to be resolved.
    """

    text: str
    index: int
    split_on: str | None
    depends_on_context: bool


@dataclass(frozen=True)
class Decomposition:
    """All sub-questions produced for one input question."""

    original: str
    parts: tuple[SubQuestion, ...]
    truncated: bool = False

    @property
    def is_compound(self) -> bool:
        """True when the question was split into more than one part."""
        return len(self.parts) > 1

    @property
    def questions(self) -> list[str]:
        """The sub-question texts in order."""
        return [part.text for part in self.parts]


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _starts_with_question(text: str) -> bool:
    words = _words(text)
    return bool(words) and words[0].lower() in _QUESTION_START_WORDS


def _is_question_like(text: str) -> bool:
    return text.rstrip().endswith("?") or _starts_with_question(text)


def _is_top_level(text: str, position: int) -> bool:
    """False when ``position`` sits inside double quotes or inside brackets."""
    depth = 0
    in_quotes = False
    for ch in text[:position]:
        if ch == '"':
            in_quotes = not in_quotes
        elif in_quotes:
            continue
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
    return depth == 0 and not in_quotes


def _boundary_kind(matched: str) -> str:
    lowered = matched.strip().lower()
    if "and also" in lowered:
        return "and_also"
    if lowered.startswith(";"):
        return "semicolon"
    return "conjunction"


def _borrow_frame(left: str, right: str) -> str | None:
    """Copy the opening "wh-word + auxiliary" of ``left`` onto ``right`` when possible."""
    left_words = left.split()
    if len(left_words) < 3:
        return None
    first = left_words[0].strip(",.;:!?").lower()
    second = left_words[1].strip(",.;:!?").lower()
    if first in QUESTION_WORDS and second in AUXILIARY_WORDS:
        return f"{left_words[0]} {left_words[1]} {right}"
    return None


def _find_boundary(text: str, min_words: int) -> tuple[str, str, str] | None:
    """Return ``(left, right, kind)`` for the first acceptable boundary in ``text``."""
    for match in _BOUNDARY_RE.finditer(text):
        if not _is_top_level(text, match.start()):
            continue
        left = text[: match.start()].strip()
        right = text[match.end():].strip()
        if len(_words(left)) < min_words or len(_words(right)) < min_words:
            continue
        kind = _boundary_kind(match.group(0))
        if kind == "conjunction":
            if not _starts_with_question(right):
                continue
            return left, right, kind
        if _is_question_like(right):
            return left, right, kind
        framed = _borrow_frame(left, right)
        if framed is None:
            continue
        return left, framed, kind
    return None


def _split_segment(body: str, min_words: int) -> list[tuple[str, str | None]]:
    """Split one segment (without its trailing question mark) into ``(text, split_on)`` pairs."""
    parts: list[tuple[str, str | None]] = []
    remaining = body
    kind_before: str | None = None
    while True:
        boundary = _find_boundary(remaining, min_words)
        if boundary is None:
            parts.append((remaining, kind_before))
            break
        left, right, kind = boundary
        parts.append((left, kind_before))
        kind_before = kind
        remaining = right
    return parts


def _finish(text: str, add_question_mark: bool) -> str:
    cleaned = text.strip().rstrip(" .;,!")
    if not cleaned:
        return ""
    cleaned = cleaned[0].upper() + cleaned[1:]
    if add_question_mark or _starts_with_question(cleaned):
        cleaned += "?"
    return cleaned


def _has_pronoun(text: str) -> bool:
    return any(word.lower() in PRONOUNS for word in _words(text))


def decompose_question(
    question: str,
    *,
    min_words: int = DEFAULT_MIN_WORDS,
    max_parts: int = DEFAULT_MAX_PARTS,
) -> Decomposition:
    """Split ``question`` into self-contained sub-questions.

    A question that cannot be split safely is returned as a single part, so the result is
    always usable. Duplicate sub-questions (ignoring case) are removed, and the output is
    capped at ``max_parts``, with ``truncated`` set when the cap was hit.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-blank string")
    if min_words < 1:
        raise ValueError("min_words must be at least 1")
    if max_parts < 1:
        raise ValueError("max_parts must be at least 1")

    text = " ".join(question.split())
    segments = [seg for seg in _QUESTION_SPLIT_RE.split(text) if seg]

    raw_parts: list[tuple[str, str | None]] = []
    for seg_index, segment in enumerate(segments):
        ends_with_q = segment.endswith("?")
        body = segment[:-1].rstrip() if ends_with_q else segment.rstrip()
        if not body:
            continue
        seg_split = "question_mark" if seg_index > 0 else None
        pieces = _split_segment(body, min_words)
        for piece_index, (piece, kind) in enumerate(pieces):
            is_last_piece = piece_index == len(pieces) - 1
            add_q = ends_with_q and is_last_piece
            cleaned = _finish(piece, add_q)
            if not cleaned:
                continue
            if kind is None and piece_index == 0:
                kind = seg_split
            raw_parts.append((cleaned, kind))

    seen: set[str] = set()
    unique: list[tuple[str, str | None]] = []
    for part_text, kind in raw_parts:
        key = part_text.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append((part_text, kind))

    truncated = len(unique) > max_parts
    unique = unique[:max_parts]
    if not unique:
        unique = [(_finish(text, text.endswith("?")) or text, None)]

    parts = tuple(
        SubQuestion(
            text=part_text,
            index=index,
            split_on=kind if index > 0 else None,
            depends_on_context=_has_pronoun(part_text),
        )
        for index, (part_text, kind) in enumerate(unique)
    )
    if truncated:
        logger.debug("decomposition of %r truncated to %d parts", question, max_parts)
    return Decomposition(original=question, parts=parts, truncated=truncated)
