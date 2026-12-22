"""Query understanding: normalization, intent, decomposition, expansion and rank fusion.

Everything in this package is standard library only, so it runs offline without the ML
dependencies used by the embedding and vector store layers.
"""
from query.decompose import Decomposition, SubQuestion, decompose_question
from query.edit_distance import Vocabulary, edit_distance, max_distance_for, within_distance
from query.expansion import ExpansionConfig, expand_query, plural_of, singular_of
from query.fusion import FusedResult, reciprocal_rank_fusion
from query.intent import Intent, IntentResult, IntentRule, RULES, classify_intent
from query.normalize import Correction, NormalizedQuery, fold_unicode, normalize_query, tokenize
from query.plan import QueryPlan, SubQueryPlan, build_query_plan

__all__ = [
    "Correction",
    "Decomposition",
    "ExpansionConfig",
    "FusedResult",
    "Intent",
    "IntentResult",
    "IntentRule",
    "NormalizedQuery",
    "QueryPlan",
    "RULES",
    "SubQueryPlan",
    "SubQuestion",
    "Vocabulary",
    "build_query_plan",
    "classify_intent",
    "decompose_question",
    "edit_distance",
    "expand_query",
    "fold_unicode",
    "max_distance_for",
    "normalize_query",
    "plural_of",
    "reciprocal_rank_fusion",
    "singular_of",
    "tokenize",
    "within_distance",
]
