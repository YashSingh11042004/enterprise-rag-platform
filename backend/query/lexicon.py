"""Static word lists shared by the query and grounding packages.

The tables are deliberately small and hand-curated. They are plain data so that a
deployment can copy and extend them without touching any logic.
"""
from __future__ import annotations

# Function words that carry little retrieval signal. Negations are kept out of this set
# on purpose: "not" or "without" can flip the meaning of a claim or a query.
STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we
    were what when where which while who whom why will with would you your yours yourself
    yourselves also may might shall must one
    """.split()
)

# Words that must survive stopword removal because they change the meaning of a sentence.
NEGATION_WORDS: frozenset[str] = frozenset({"no", "not", "nor", "never", "none", "without", "cannot"})

QUESTION_WORDS: frozenset[str] = frozenset(
    {"what", "which", "who", "whom", "whose", "when", "where", "why", "how"}
)

AUXILIARY_WORDS: frozenset[str] = frozenset(
    {
        "is", "are", "was", "were", "do", "does", "did", "can", "could", "should",
        "would", "will", "has", "have", "had", "may", "might", "must",
    }
)

# Abbreviation -> expansion. Keys are lowercase. Keys containing dots are matched literally.
ABBREVIATIONS: dict[str, str] = {
    "e.g.": "for example",
    "i.e.": "that is",
    "etc.": "et cetera",
    "w.r.t.": "with respect to",
    "vs.": "versus",
    "approx.": "approximately",
    "dept": "department",
    "dept.": "department",
    "govt": "government",
    "mgmt": "management",
    "config": "configuration",
    "auth": "authentication",
    "info": "information",
    "docs": "documentation",
    "repo": "repository",
    "db": "database",
    "kpi": "key performance indicator",
    "kpis": "key performance indicators",
    "sla": "service level agreement",
    "slas": "service level agreements",
    "api": "application programming interface",
    "apis": "application programming interfaces",
    "faq": "frequently asked question",
    "faqs": "frequently asked questions",
    "llm": "large language model",
    "llms": "large language models",
    "rag": "retrieval augmented generation",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "roi": "return on investment",
    "fy": "fiscal year",
    "hq": "headquarters",
    "ceo": "chief executive officer",
    "cfo": "chief financial officer",
    "cto": "chief technology officer",
    "sop": "standard operating procedure",
    "sops": "standard operating procedures",
    "pto": "paid time off",
}

# Single-word synonym table used for query expansion. Each key maps to alternatives that
# keep the meaning of the query intact in an enterprise-document setting.
SYNONYMS: dict[str, tuple[str, ...]] = {
    "increase": ("rise", "grow"),
    "decrease": ("reduce", "decline"),
    "reduce": ("decrease", "lower", "cut"),
    "cost": ("price", "expense"),
    "price": ("cost", "fee"),
    "error": ("fault", "failure"),
    "fix": ("repair", "resolve"),
    "start": ("begin", "launch"),
    "end": ("finish", "stop"),
    "delete": ("remove", "erase"),
    "remove": ("delete", "eliminate"),
    "create": ("make", "build"),
    "build": ("create", "construct"),
    "buy": ("purchase",),
    "purchase": ("buy",),
    "employee": ("staff", "worker"),
    "customer": ("client", "buyer"),
    "problem": ("issue", "defect"),
    "issue": ("problem",),
    "rule": ("policy", "guideline"),
    "policy": ("rule", "guideline"),
    "fast": ("quick", "rapid"),
    "quick": ("fast", "rapid"),
    "big": ("large",),
    "large": ("big", "huge"),
    "small": ("little", "tiny"),
    "maximum": ("max", "upper limit"),
    "minimum": ("min", "lower limit"),
    "setup": ("installation", "configuration"),
    "explain": ("describe", "clarify"),
    "describe": ("explain",),
    "refund": ("reimbursement",),
    "approve": ("authorize", "sign off"),
}

# Typographic characters folded to ASCII before any other processing.
CHARACTER_FOLDS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u2026": "...",
}
