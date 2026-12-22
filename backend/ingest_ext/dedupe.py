"""Near-duplicate detection for documents using simhash fingerprints.

A document is reduced to a ``bits``-wide fingerprint: every word shingle (a run
of ``shingle_size`` consecutive tokens) is hashed, the hashes vote bit by bit
with their occurrence counts as weights, and the majority vote becomes the
fingerprint. Documents with mostly the same text get fingerprints that differ
in only a few bits, so the Hamming distance between fingerprints estimates how
different two documents are.

Comparing every pair of documents is quadratic. ``SimhashIndex`` splits each
fingerprint into ``max_distance + 1`` bands. Two fingerprints that differ in at
most ``max_distance`` bits must agree exactly on at least one band (pigeonhole
principle), so the index only compares documents that share a band value. The
candidate set is therefore exact for the distance threshold, not approximate.
"""
from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

logger = logging.getLogger(__name__)

DEFAULT_BITS = 64
DEFAULT_MAX_DISTANCE = 3
DEFAULT_SHINGLE_SIZE = 3

_TOKEN_RE = re.compile(r"[^\W_]+")


def tokens_of(text: str) -> list[str]:
    """Lower-case letter and digit tokens of ``text``, in order."""
    return _TOKEN_RE.findall(text.lower())


def shingles(text: str, size: int = DEFAULT_SHINGLE_SIZE) -> list[str]:
    """Return the word shingles of ``text``.

    A text with fewer tokens than ``size`` yields one shingle made of all of its
    tokens, so short texts still fingerprint. Text without tokens yields none.
    """
    if size < 1:
        raise ValueError(f"shingle size must be at least 1, got {size}")
    tokens = tokens_of(text)
    if not tokens:
        return []
    if len(tokens) < size:
        return [" ".join(tokens)]
    return [" ".join(tokens[i:i + size]) for i in range(len(tokens) - size + 1)]


def _hash_feature(feature: str, bits: int) -> int:
    """Stable ``bits``-wide hash of one shingle (BLAKE2b, independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest, "big") & ((1 << bits) - 1)


def _validate_bits(bits: int) -> None:
    if not 8 <= bits <= 128:
        raise ValueError(f"bits must be between 8 and 128, got {bits}")


def simhash(text: str, *, shingle_size: int = DEFAULT_SHINGLE_SIZE, bits: int = DEFAULT_BITS) -> int:
    """Return the simhash fingerprint of ``text``.

    Text without any token has fingerprint 0. Callers that need to tell empty
    text apart from a real fingerprint should check ``shingles`` first, as
    ``SimhashIndex.add`` does.
    """
    _validate_bits(bits)
    features = shingles(text, shingle_size)
    if not features:
        return 0
    votes = [0] * bits
    for feature, weight in Counter(features).items():
        hashed = _hash_feature(feature, bits)
        for position in range(bits):
            if (hashed >> position) & 1:
                votes[position] += weight
            else:
                votes[position] -= weight
    fingerprint = 0
    for position, total in enumerate(votes):
        if total > 0:
            fingerprint |= 1 << position
    return fingerprint


def hamming_distance(a: int, b: int, bits: int = DEFAULT_BITS) -> int:
    """Number of bit positions (below ``bits``) where ``a`` and ``b`` differ."""
    _validate_bits(bits)
    mask = (1 << bits) - 1
    return ((a ^ b) & mask).bit_count()


def fingerprint_similarity(a: int, b: int, bits: int = DEFAULT_BITS) -> float:
    """Fraction of matching bits, from 0.0 (opposite) to 1.0 (identical fingerprints)."""
    return 1.0 - hamming_distance(a, b, bits) / bits


def is_near_duplicate(a: str, b: str, *, max_distance: int = DEFAULT_MAX_DISTANCE,
                      shingle_size: int = DEFAULT_SHINGLE_SIZE, bits: int = DEFAULT_BITS) -> bool:
    """True when two texts have fingerprints within ``max_distance`` bits.

    Texts without tokens are never near-duplicates of anything.
    """
    if not shingles(a, shingle_size) or not shingles(b, shingle_size):
        return False
    fp_a = simhash(a, shingle_size=shingle_size, bits=bits)
    fp_b = simhash(b, shingle_size=shingle_size, bits=bits)
    return hamming_distance(fp_a, fp_b, bits) <= max_distance


def band_ranges(bits: int, parts: int) -> list[tuple[int, int]]:
    """Split ``bits`` into ``parts`` contiguous bands, returned as (shift, width) pairs.

    Earlier bands take the extra bits when the split is uneven, so the widths
    differ by at most one.
    """
    if parts < 1 or parts > bits:
        raise ValueError(f"cannot split {bits} bits into {parts} bands")
    base, extra = divmod(bits, parts)
    ranges: list[tuple[int, int]] = []
    shift = 0
    for index in range(parts):
        width = base + (1 if index < extra else 0)
        ranges.append((shift, width))
        shift += width
    return ranges


@dataclass(frozen=True)
class SimilarDocument:
    """A document returned by a similarity query, with its distance from the probe."""

    doc_id: str
    distance: int
    similarity: float


@dataclass
class DedupeResult:
    """Outcome of ``SimhashIndex.deduplicate``.

    ``kept`` lists the ids that survived in input order. ``duplicates`` maps each
    dropped id to the earlier kept id it matched, and ``distances`` gives the
    Hamming distance of that match.
    """

    kept: list[str] = field(default_factory=list)
    duplicates: dict[str, str] = field(default_factory=dict)
    distances: dict[str, int] = field(default_factory=dict)

    @property
    def duplicate_count(self) -> int:
        """How many documents were dropped as duplicates."""
        return len(self.duplicates)


class SimhashIndex:
    """Banded index of document fingerprints for near-duplicate lookup.

    Parameters
    ----------
    bits:
        Fingerprint width, between 8 and 128.
    max_distance:
        Largest Hamming distance a query may ask for. Must be below ``bits``.
    shingle_size:
        Number of consecutive tokens per shingle.
    """

    def __init__(
        self,
        *,
        bits: int = DEFAULT_BITS,
        max_distance: int = DEFAULT_MAX_DISTANCE,
        shingle_size: int = DEFAULT_SHINGLE_SIZE,
    ) -> None:
        _validate_bits(bits)
        if not 0 <= max_distance < bits:
            raise ValueError(f"max_distance must be in [0, {bits}), got {max_distance}")
        if shingle_size < 1:
            raise ValueError(f"shingle_size must be at least 1, got {shingle_size}")
        self.bits = bits
        self.max_distance = max_distance
        self.shingle_size = shingle_size
        self._bands = band_ranges(bits, max_distance + 1)
        self._fingerprints: dict[str, int] = {}
        self._buckets: dict[tuple[int, int], set[str]] = defaultdict(set)

    def __len__(self) -> int:
        return len(self._fingerprints)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._fingerprints

    def fingerprint(self, text: str) -> int:
        """Fingerprint ``text`` with this index's settings."""
        return simhash(text, shingle_size=self.shingle_size, bits=self.bits)

    def fingerprint_of(self, doc_id: str) -> int | None:
        """The stored fingerprint for ``doc_id``, or None if it is not indexed."""
        return self._fingerprints.get(doc_id)

    def add(self, doc_id: str, text: str) -> int | None:
        """Index ``text`` under ``doc_id`` and return its fingerprint.

        Returns None without indexing when the text has no tokens, because such
        a document cannot be compared with anything. Raises ``ValueError`` if
        ``doc_id`` is already indexed; call ``remove`` first to replace it.
        """
        if doc_id in self._fingerprints:
            raise ValueError(f"document {doc_id!r} is already indexed")
        if not shingles(text, self.shingle_size):
            logger.debug("skipping document %r with no tokens", doc_id)
            return None
        fp = self.fingerprint(text)
        self._fingerprints[doc_id] = fp
        for band_index, key in enumerate(self._band_keys(fp)):
            self._buckets[(band_index, key)].add(doc_id)
        return fp

    def remove(self, doc_id: str) -> bool:
        """Drop ``doc_id`` from the index. Returns False if it was not indexed."""
        fp = self._fingerprints.pop(doc_id, None)
        if fp is None:
            return False
        for band_index, key in enumerate(self._band_keys(fp)):
            bucket = self._buckets.get((band_index, key))
            if bucket is None:
                continue
            bucket.discard(doc_id)
            if not bucket:
                del self._buckets[(band_index, key)]
        return True

    def candidates(self, fingerprint: int) -> set[str]:
        """Indexed ids that share at least one band with ``fingerprint``.

        This is a superset of the ids within ``max_distance`` of it.
        """
        found: set[str] = set()
        for band_index, key in enumerate(self._band_keys(fingerprint)):
            found.update(self._buckets.get((band_index, key), ()))
        return found

    def query_fingerprint(
        self,
        fingerprint: int,
        *,
        max_distance: int | None = None,
        exclude: str | None = None,
    ) -> list[SimilarDocument]:
        """Indexed documents within ``max_distance`` bits of ``fingerprint``, nearest first."""
        limit = self._checked_distance(max_distance)
        results: list[SimilarDocument] = []
        for doc_id in self.candidates(fingerprint):
            if doc_id == exclude:
                continue
            distance = hamming_distance(fingerprint, self._fingerprints[doc_id], self.bits)
            if distance <= limit:
                results.append(SimilarDocument(
                    doc_id=doc_id,
                    distance=distance,
                    similarity=fingerprint_similarity(fingerprint, self._fingerprints[doc_id], self.bits),
                ))
        results.sort(key=lambda item: (item.distance, item.doc_id))
        return results

    def query(self, text: str, *, max_distance: int | None = None) -> list[SimilarDocument]:
        """Indexed documents similar to ``text``, nearest first. Empty for text without tokens."""
        if not shingles(text, self.shingle_size):
            return []
        return self.query_fingerprint(self.fingerprint(text), max_distance=max_distance)

    def is_duplicate(self, text: str, *, max_distance: int | None = None) -> bool:
        """True when ``text`` has at least one indexed neighbour within the distance."""
        return bool(self.query(text, max_distance=max_distance))

    def near_duplicate_groups(self, *, max_distance: int | None = None) -> list[list[str]]:
        """Connected groups of indexed documents that are near-duplicates of each other.

        Two documents are linked when their distance is within the limit. Groups
        are transitive: A near B and B near C puts A, B and C in one group. Only
        groups with at least two members are returned, sorted by their first id.
        """
        limit = self._checked_distance(max_distance)
        parent: dict[str, str] = {doc_id: doc_id for doc_id in self._fingerprints}

        def find(item: str) -> str:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for doc_id in sorted(self._fingerprints):
            for neighbour in self.query_fingerprint(
                self._fingerprints[doc_id], max_distance=limit, exclude=doc_id
            ):
                root_a, root_b = find(doc_id), find(neighbour.doc_id)
                if root_a != root_b:
                    parent[max(root_a, root_b)] = min(root_a, root_b)

        groups: dict[str, list[str]] = defaultdict(list)
        for doc_id in self._fingerprints:
            groups[find(doc_id)].append(doc_id)
        result = [sorted(members) for members in groups.values() if len(members) > 1]
        return sorted(result, key=lambda members: members[0])

    def deduplicate(
        self,
        documents: Iterable[tuple[str, str]],
        *,
        max_distance: int | None = None,
    ) -> DedupeResult:
        """Keep the first document of each near-duplicate cluster and report the rest.

        ``documents`` yields ``(doc_id, text)`` pairs. Each document is compared
        with the documents already kept, so the earliest occurrence wins. The
        index is left holding only the kept documents.
        """
        limit = self._checked_distance(max_distance)
        result = DedupeResult()
        for doc_id, text in documents:
            if doc_id in self._fingerprints:
                raise ValueError(f"document {doc_id!r} appears more than once in the input")
            matches = self.query(text, max_distance=limit)
            if matches:
                best = matches[0]
                result.duplicates[doc_id] = best.doc_id
                result.distances[doc_id] = best.distance
                continue
            self.add(doc_id, text)
            result.kept.append(doc_id)
        logger.info(
            "deduplicated %d documents: kept %d, dropped %d",
            len(result.kept) + result.duplicate_count,
            len(result.kept),
            result.duplicate_count,
        )
        return result

    def _band_keys(self, fingerprint: int) -> list[int]:
        return [
            (fingerprint >> shift) & ((1 << width) - 1)
            for shift, width in self._bands
        ]

    def _checked_distance(self, max_distance: int | None) -> int:
        if max_distance is None:
            return self.max_distance
        if not 0 <= max_distance <= self.max_distance:
            raise ValueError(
                f"max_distance must be between 0 and the index limit {self.max_distance}, "
                f"got {max_distance}"
            )
        return max_distance
