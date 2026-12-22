"""Offline token estimator for mixed English prose and source code.

No tokenizer model is available offline, so this module uses a documented heuristic that
approximates the byte-pair tokenizers used by current LLMs closely enough to enforce a
context budget with a safety margin:

Prose mode
    * ASCII letter run of length n: ``ceil(n / 4)`` tokens (about four characters per token).
    * Digit run of length n: ``ceil(n / 3)`` tokens.
    * Non-ASCII letter run of length n: ``n`` tokens (CJK and many accented scripts cost about
      one token per character).
    * Each symbol character (punctuation, operators, brackets): one token.
    * Whitespace and newlines: free.

Code mode
    * Identifiers are split at underscores and camel-case boundaries. Each segment of length
      n costs ``ceil(n / 3)`` tokens, since identifiers are shorter than prose words.
    * Runs of two or more spaces cost ``ceil(n / 4)`` tokens, which approximates indentation.
    * Digits and symbols are counted as in prose mode.

Auto mode (the default) selects code mode when :func:`is_code_like` says the text looks
like code. The estimate is additive across whitespace-separated pieces, so the sum of the
estimates of parts joined by newlines equals the estimate of the joined text (for a single
mode).
"""
from __future__ import annotations

import math
import re

MODES: tuple[str, ...] = ("auto", "prose", "code")

_TOKEN_RE = re.compile(
    r"(?P<ascii>[A-Za-z]+)"
    r"|(?P<digits>[0-9]+)"
    r"|(?P<word>[^\W\d_]+)"
    r"|(?P<space>[ \t]+)"
    r"|(?P<symbol>[^\s])"
)
_CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_CODE_HINTS_RE = re.compile(
    r"^\s*(?:def |class |import |from \S+ import |function |const |let |var |return |if \(|for \(|#include)",
    re.MULTILINE,
)
_SYMBOL_CHARS = frozenset("{}()[];=<>+-*/&|!%^~\\$#@:")
CODE_SYMBOL_DENSITY = 0.12
CODE_INDENT_LINE_RATIO = 0.25


def is_code_like(text: str) -> bool:
    """Heuristic: True when the text looks like source code rather than prose.

    Code is detected from either a high density of operator and bracket characters, or a
    substantial share of indented lines, or language keywords at the start of a line.
    """
    if not text or not text.strip():
        return False
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False
    symbol_density = sum(1 for ch in non_space if ch in _SYMBOL_CHARS) / len(non_space)
    if symbol_density >= CODE_SYMBOL_DENSITY:
        return True
    lines = [line for line in text.splitlines() if line.strip()]
    if lines:
        indented = sum(1 for line in lines if line.startswith(("    ", "\t")))
        if indented / len(lines) >= CODE_INDENT_LINE_RATIO:
            return True
    return bool(_CODE_HINTS_RE.search(text))


def _resolve_mode(text: str, mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "auto":
        return "code" if is_code_like(text) else "prose"
    return mode


def _ascii_cost(run: str, mode: str) -> int:
    if mode == "prose":
        return max(1, math.ceil(len(run) / 4))
    segments = _CAMEL_RE.findall(run) or [run]
    return sum(max(1, math.ceil(len(segment) / 3)) for segment in segments)


def estimate_tokens(text: str, mode: str = "auto") -> int:
    """Estimated number of LLM tokens in ``text``.

    ``mode`` is ``"auto"``, ``"prose"`` or ``"code"``. An empty string costs zero tokens.
    """
    if not text:
        return 0
    resolved = _resolve_mode(text, mode)
    total = 0
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup
        value = match.group(0)
        if kind == "ascii":
            total += _ascii_cost(value, resolved)
        elif kind == "digits":
            total += math.ceil(len(value) / 3)
        elif kind == "word":
            total += len(value)
        elif kind == "space":
            if resolved == "code" and len(value) >= 2:
                total += math.ceil(len(value) / 4)
        elif kind == "symbol":
            total += 1
    return total


def truncate_to_budget(text: str, budget: int, mode: str = "auto") -> str:
    """Longest prefix of ``text`` (cut at a whitespace boundary) within ``budget`` tokens.

    The mode is resolved once from the full text so that the search is monotone. Returns
    the empty string when the budget is zero.
    """
    if budget < 0:
        raise ValueError("budget must not be negative")
    if budget == 0 or not text:
        return ""
    resolved = _resolve_mode(text, mode)
    if estimate_tokens(text, resolved) <= budget:
        return text
    cut_points = [m.start() for m in re.finditer(r"\s", text)]
    low, high = 0, len(cut_points) - 1
    best = -1
    while low <= high:
        middle = (low + high) // 2
        candidate = text[: cut_points[middle]].rstrip()
        if estimate_tokens(candidate, resolved) <= budget:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best < 0:
        return ""
    return text[: cut_points[best]].rstrip()
