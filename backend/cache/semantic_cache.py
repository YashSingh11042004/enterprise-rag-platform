"""Semantic answer cache keyed by query similarity instead of exact query text.

Queries are turned into sparse bag-of-words vectors with the hashing trick: each
token is hashed with BLAKE2b (stable across processes, unlike ``hash()``) into one
of ``dimensions`` buckets, term counts are dampened with ``1 + log(tf)`` and the
vector is L2-normalised. Two queries are considered the same question when the
cosine similarity of their vectors reaches ``threshold``.

Answers can be tagged and linked to the document ids they were built from, so a
document that changes or is removed can invalidate every answer that depends on
it. Lookups scan the live entries, which is linear in the cache size and fits
caches of a few thousand answers.

Everything runs offline in pure Python.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

from cache.lru import Clock

logger = logging.getLogger(__name__)

SparseVector = dict[int, float]

_TOKEN_RE = re.compile(r"[^\W_]+")

STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with", "you",
})


def normalize_query(text: str) -> str:
    """Lower-case ``text``, collapse runs of whitespace and strip the ends."""
    return " ".join(text.lower().split())


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Split ``text`` into lower-case letter and digit tokens.

    When ``drop_stopwords`` is set, common function words are removed. If that
    would remove every token, the unfiltered tokens are returned instead, so a
    query such as "what is the" still produces a usable vector.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if not drop_stopwords:
        return tokens
    kept = [t for t in tokens if t not in STOPWORDS]
    return kept or tokens


class BagOfWordsVectorizer:
    """Hashing-trick bag-of-words vectorizer producing L2-normalised sparse vectors.

    Parameters
    ----------
    dimensions:
        Number of hash buckets. Collisions are rare when this is much larger than
        the vocabulary and harmless for similarity ranking.
    use_bigrams:
        Also hash adjacent token pairs, which makes word order matter a little.
    drop_stopwords:
        Remove common English function words before hashing (see ``tokenize``).
    """

    def __init__(
        self,
        dimensions: int = 1024,
        use_bigrams: bool = False,
        drop_stopwords: bool = True,
    ) -> None:
        if dimensions < 2:
            raise ValueError(f"dimensions must be at least 2, got {dimensions}")
        self.dimensions = dimensions
        self.use_bigrams = use_bigrams
        self.drop_stopwords = drop_stopwords

    def bucket(self, feature: str) -> int:
        """Return the stable hash bucket for one feature string."""
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimensions

    def vectorize(self, text: str) -> SparseVector:
        """Return the unit-length sparse vector for ``text``.

        Text with no letters or digits gives an empty dict, which has zero
        similarity to everything.
        """
        tokens = tokenize(text, drop_stopwords=self.drop_stopwords)
        if not tokens:
            return {}
        features = list(tokens)
        if self.use_bigrams:
            features.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
        buckets: dict[int, float] = defaultdict(float)
        for feature, count in Counter(features).items():
            buckets[self.bucket(feature)] += 1.0 + math.log(count)
        norm = math.sqrt(sum(w * w for w in buckets.values()))
        if norm == 0.0:
            return {}
        return {index: weight / norm for index, weight in buckets.items()}


def cosine_similarity(a: SparseVector, b: SparseVector) -> float:
    """Cosine similarity of two sparse vectors. Returns 0.0 if either is empty."""
    if not a or not b:
        return 0.0
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    dot = sum(weight * large.get(index, 0.0) for index, weight in small.items())
    norm_a = math.sqrt(sum(w * w for w in a.values()))
    norm_b = math.sqrt(sum(w * w for w in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass(frozen=True)
class SemanticHit:
    """A cache hit: the stored answer and how similar its question was to the lookup."""

    entry_id: int
    cached_query: str
    answer: str
    similarity: float
    sources: tuple[str, ...]
    tags: frozenset[str]
    document_ids: frozenset[str]


@dataclass
class SemanticCacheStats:
    """Usage counters for a ``SemanticCache``."""

    lookups: int = 0
    hits: int = 0
    misses: int = 0
    stores: int = 0
    evictions: int = 0
    expirations: int = 0
    invalidations: int = 0

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that returned an answer. 0.0 before any lookup."""
        return self.hits / self.lookups if self.lookups else 0.0

    def to_dict(self) -> Mapping[str, float]:
        """Flatten the counters, including the hit rate, for logging or JSON output."""
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 6),
            "stores": self.stores,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "invalidations": self.invalidations,
        }


@dataclass
class _CachedAnswer:
    entry_id: int
    query: str
    normalized: str
    answer: str
    vector: SparseVector
    sources: tuple[str, ...]
    tags: frozenset[str]
    document_ids: frozenset[str]
    expires_at: float | None = None


def _clean_labels(values: Iterable[str], kind: str, lower: bool) -> frozenset[str]:
    cleaned: set[str] = set()
    for value in values:
        label = value.strip()
        if lower:
            label = label.lower()
        if not label:
            raise ValueError(f"{kind} labels must not be empty")
        cleaned.add(label)
    return frozenset(cleaned)


class SemanticCache:
    """Answer cache that reuses an answer when a new query is similar enough to a cached one.

    Parameters
    ----------
    threshold:
        Minimum cosine similarity (0 < threshold <= 1) for a lookup to count as a hit.
    max_entries:
        Capacity. When full, the least recently used answer is evicted.
    default_ttl:
        Seconds an answer stays valid. ``None`` means no expiry unless ``put`` sets one.
    vectorizer:
        Vectorizer used for queries. Defaults to a 1024-bucket unigram vectorizer.
    clock:
        Callable returning seconds. Defaults to ``time.monotonic``.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.8,
        max_entries: int = 500,
        default_ttl: float | None = None,
        vectorizer: BagOfWordsVectorizer | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries}")
        if default_ttl is not None and default_ttl <= 0:
            raise ValueError(f"default_ttl must be positive or None, got {default_ttl}")
        self.threshold = threshold
        self.max_entries = max_entries
        self.default_ttl = default_ttl
        self._vectorizer = vectorizer or BagOfWordsVectorizer()
        self._clock = clock
        self._entries: OrderedDict[int, _CachedAnswer] = OrderedDict()
        self._by_normalized: dict[str, int] = {}
        self._by_tag: dict[str, set[int]] = defaultdict(set)
        self._by_document: dict[str, set[int]] = defaultdict(set)
        self._next_id = 1
        self._lock = threading.RLock()
        self._stats = SemanticCacheStats()

    @property
    def stats(self) -> SemanticCacheStats:
        """A copy of the usage counters."""
        with self._lock:
            return SemanticCacheStats(**vars(self._stats))

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._entries)

    def put(
        self,
        query: str,
        answer: str,
        *,
        sources: Iterable[str] = (),
        document_ids: Iterable[str] = (),
        tags: Iterable[str] = (),
        ttl: float | None = None,
    ) -> int:
        """Cache ``answer`` for ``query`` and return the new entry id.

        Storing a query whose normalised text is already cached replaces the old
        answer. Tags are lower-cased and document ids are kept as given.
        """
        normalized = normalize_query(query)
        if not normalized:
            raise ValueError("query must not be empty")
        if not answer or not answer.strip():
            raise ValueError("answer must not be empty")
        vector = self._vectorizer.vectorize(normalized)
        if not vector:
            raise ValueError("query has no letters or digits to index")
        if ttl is not None and ttl <= 0:
            raise ValueError(f"ttl must be positive, got {ttl}")
        doc_ids = _clean_labels(document_ids, "document id", lower=False)
        tag_set = _clean_labels(tags, "tag", lower=True)
        source_tuple = tuple(s.strip() for s in sources if s and s.strip())
        with self._lock:
            now = self._clock()
            effective_ttl = ttl if ttl is not None else self.default_ttl
            expires_at = None if effective_ttl is None else now + effective_ttl
            previous = self._by_normalized.get(normalized)
            if previous is not None:
                self._remove_locked(previous)
            entry_id = self._next_id
            self._next_id += 1
            entry = _CachedAnswer(
                entry_id=entry_id,
                query=query.strip(),
                normalized=normalized,
                answer=answer,
                vector=vector,
                sources=source_tuple,
                tags=tag_set,
                document_ids=doc_ids,
                expires_at=expires_at,
            )
            self._entries[entry_id] = entry
            self._by_normalized[normalized] = entry_id
            for tag in tag_set:
                self._by_tag[tag].add(entry_id)
            for doc_id in doc_ids:
                self._by_document[doc_id].add(entry_id)
            self._stats.stores += 1
            self._enforce_capacity_locked(now)
            return entry_id

    def lookup(self, query: str) -> SemanticHit | None:
        """Return the most similar live answer if it reaches the threshold, else None.

        Ties are broken in favour of the most recently stored answer. A hit
        refreshes that answer's recency.
        """
        normalized = normalize_query(query)
        vector = self._vectorizer.vectorize(normalized) if normalized else {}
        with self._lock:
            self._purge_expired_locked(self._clock())
            self._stats.lookups += 1
            if not vector:
                self._stats.misses += 1
                return None
            best: _CachedAnswer | None = None
            best_similarity = -1.0
            for entry in reversed(list(self._entries.values())):
                if entry.normalized == normalized:
                    similarity = 1.0
                else:
                    similarity = cosine_similarity(vector, entry.vector)
                if similarity > best_similarity:
                    best, best_similarity = entry, similarity
            if best is None or best_similarity < self.threshold:
                self._stats.misses += 1
                return None
            self._entries.move_to_end(best.entry_id)
            self._stats.hits += 1
            return SemanticHit(
                entry_id=best.entry_id,
                cached_query=best.query,
                answer=best.answer,
                similarity=round(best_similarity, 6),
                sources=best.sources,
                tags=best.tags,
                document_ids=best.document_ids,
            )

    def invalidate_document(self, document_id: str) -> int:
        """Remove every answer built from ``document_id``. Returns how many were removed."""
        return self._invalidate_index(self._by_document, document_id.strip())

    def invalidate_documents(self, document_ids: Iterable[str]) -> int:
        """Invalidate several documents at once and return the total removed."""
        return sum(self.invalidate_document(doc_id) for doc_id in set(document_ids))

    def invalidate_tag(self, tag: str) -> int:
        """Remove every answer carrying ``tag`` (case-insensitive). Returns the count removed."""
        return self._invalidate_index(self._by_tag, tag.strip().lower())

    def invalidate_where(self, predicate: Callable[[SemanticHit], bool]) -> int:
        """Remove answers for which ``predicate`` returns True and return the count.

        The predicate receives a ``SemanticHit`` built with similarity 1.0.
        """
        with self._lock:
            doomed = [
                entry.entry_id
                for entry in self._entries.values()
                if predicate(self._as_hit(entry, 1.0))
            ]
            for entry_id in doomed:
                self._remove_locked(entry_id)
            self._stats.invalidations += len(doomed)
            return len(doomed)

    def clear(self) -> None:
        """Remove every answer. Statistics are kept."""
        with self._lock:
            self._entries.clear()
            self._by_normalized.clear()
            self._by_tag.clear()
            self._by_document.clear()

    def tags(self) -> list[str]:
        """Sorted tags that currently label at least one live answer."""
        with self._lock:
            return sorted(tag for tag, ids in self._by_tag.items() if ids)

    def _invalidate_index(self, index: dict[str, set[int]], key: str) -> int:
        with self._lock:
            ids = list(index.get(key, ()))
            for entry_id in ids:
                self._remove_locked(entry_id)
            self._stats.invalidations += len(ids)
            return len(ids)

    def _as_hit(self, entry: _CachedAnswer, similarity: float) -> SemanticHit:
        return SemanticHit(
            entry_id=entry.entry_id,
            cached_query=entry.query,
            answer=entry.answer,
            similarity=similarity,
            sources=entry.sources,
            tags=entry.tags,
            document_ids=entry.document_ids,
        )

    def _remove_locked(self, entry_id: int) -> _CachedAnswer | None:
        entry = self._entries.pop(entry_id, None)
        if entry is None:
            return None
        if self._by_normalized.get(entry.normalized) == entry_id:
            del self._by_normalized[entry.normalized]
        for tag in entry.tags:
            self._discard_from_index(self._by_tag, tag, entry_id)
        for doc_id in entry.document_ids:
            self._discard_from_index(self._by_document, doc_id, entry_id)
        return entry

    @staticmethod
    def _discard_from_index(index: dict[str, set[int]], key: str, entry_id: int) -> None:
        members = index.get(key)
        if members is None:
            return
        members.discard(entry_id)
        if not members:
            del index[key]

    def _purge_expired_locked(self, now: float) -> int:
        expired = [
            entry.entry_id
            for entry in self._entries.values()
            if entry.expires_at is not None and now >= entry.expires_at
        ]
        for entry_id in expired:
            self._remove_locked(entry_id)
        self._stats.expirations += len(expired)
        if expired:
            logger.debug("semantic cache purged %d expired answers", len(expired))
        return len(expired)

    def _enforce_capacity_locked(self, now: float) -> None:
        if len(self._entries) <= self.max_entries:
            return
        self._purge_expired_locked(now)
        while len(self._entries) > self.max_entries:
            oldest_id = next(iter(self._entries))
            self._remove_locked(oldest_id)
            self._stats.evictions += 1
            logger.debug("semantic cache evicted answer %d", oldest_id)
