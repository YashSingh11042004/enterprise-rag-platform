"""Context assembly: token estimation, near-duplicate removal, budgeted packing and citations.

Standard library only. The token estimator is a documented offline heuristic, so budgets
are approximate but conservative.
"""
from context.citations import (
    CitationIndex,
    CitationMarker,
    SourceRef,
    cited_numbers,
    format_markers,
    parse_citation_markers,
    strip_citation_markers,
    with_source_list,
)
from context.budget import ContextBudget, per_question_budgets, split_budget
from context.dedupe import DedupeResult, DuplicateRecord, dedupe_chunks, jaccard, shingles
from context.merge import merge_adjacent_chunks, remove_overlap
from context.packer import DroppedChunk, PackedContext, pack_context, render_block
from context.similarity import cosine_similarity, term_counts
from context.tokens import estimate_tokens, is_code_like, truncate_to_budget

__all__ = [
    "CitationIndex",
    "CitationMarker",
    "ContextBudget",
    "DedupeResult",
    "DroppedChunk",
    "DuplicateRecord",
    "PackedContext",
    "SourceRef",
    "cited_numbers",
    "cosine_similarity",
    "dedupe_chunks",
    "estimate_tokens",
    "format_markers",
    "is_code_like",
    "jaccard",
    "merge_adjacent_chunks",
    "pack_context",
    "parse_citation_markers",
    "per_question_budgets",
    "remove_overlap",
    "render_block",
    "shingles",
    "split_budget",
    "strip_citation_markers",
    "term_counts",
    "truncate_to_budget",
    "with_source_list",
]
