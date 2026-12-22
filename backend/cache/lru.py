"""Thread-safe generic LRU cache with per-entry TTL and hit/miss statistics.

Entries are kept in recency order. A lookup or a write marks an entry as the
most recently used; when the cache is over capacity the least recently used
entry is evicted. Each entry may carry its own time-to-live in seconds. The
clock is injectable (any zero-argument callable returning seconds as a float),
which keeps expiry deterministic in tests.

The cache is pure Python with no third-party dependencies.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Generic, Hashable, Mapping, TypeVar, cast

logger = logging.getLogger(__name__)

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
Clock = Callable[[], float]

_MISSING: object = object()


@dataclass
class CacheStats:
    """Counters describing how a cache has been used since it was created or reset."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    sets: int = 0

    @property
    def lookups(self) -> int:
        """Total number of ``get`` calls that were answered (hit or miss)."""
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        """Fraction of lookups that were hits. Returns 0.0 before any lookup."""
        lookups = self.lookups
        return self.hits / lookups if lookups else 0.0

    def snapshot(self) -> CacheStats:
        """Return an independent copy of the current counters."""
        return CacheStats(
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            expirations=self.expirations,
            sets=self.sets,
        )

    def to_dict(self) -> Mapping[str, float]:
        """Flatten the counters, including derived values, for logging or JSON output."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "lookups": self.lookups,
            "hit_rate": round(self.hit_rate, 6),
            "evictions": self.evictions,
            "expirations": self.expirations,
            "sets": self.sets,
        }


@dataclass
class _Entry:
    """A stored value and the clock reading at which it expires (None means never)."""

    value: object
    expires_at: float | None


class LRUCache(Generic[K, V]):
    """Bounded mapping that evicts the least recently used entry and honours TTLs.

    Expired entries are removed lazily: when they are looked up, when the cache
    needs room, when ``purge_expired`` is called, or when ``len`` is read. An
    entry removed because its TTL elapsed counts as an expiration, not an
    eviction. An entry removed to make room counts as an eviction.

    Parameters
    ----------
    max_size:
        Maximum number of live entries. Must be at least 1.
    default_ttl:
        Seconds an entry lives when ``put`` is called without a ``ttl``. ``None``
        means entries never expire by default.
    clock:
        Callable returning the current time in seconds. Defaults to
        ``time.monotonic``.
    """

    def __init__(
        self,
        max_size: int,
        default_ttl: float | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be at least 1, got {max_size}")
        if default_ttl is not None and default_ttl <= 0:
            raise ValueError(f"default_ttl must be positive or None, got {default_ttl}")
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._clock = clock
        self._data: OrderedDict[K, _Entry] = OrderedDict()
        self._lock = threading.RLock()
        self._stats = CacheStats()

    @property
    def max_size(self) -> int:
        """Configured capacity."""
        return self._max_size

    @property
    def default_ttl(self) -> float | None:
        """TTL applied to entries stored without an explicit ``ttl``."""
        return self._default_ttl

    @property
    def stats(self) -> CacheStats:
        """A snapshot of the usage counters."""
        with self._lock:
            return self._stats.snapshot()

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._clock())
            return len(self._data)

    def __contains__(self, key: object) -> bool:
        """True when ``key`` holds a live (unexpired) entry. Does not affect stats or recency."""
        with self._lock:
            entry = self._data.get(key)  # type: ignore[call-overload]
            return entry is not None and not self._is_expired(entry, self._clock())

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value for ``key`` and mark it most recently used.

        Returns ``default`` (and counts a miss) when the key is absent or expired.
        """
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._stats.misses += 1
                return default
            if self._is_expired(entry, self._clock()):
                del self._data[key]
                self._stats.expirations += 1
                self._stats.misses += 1
                logger.debug("cache entry expired on lookup: %r", key)
                return default
            self._data.move_to_end(key)
            self._stats.hits += 1
            return cast(V, entry.value)

    def peek(self, key: K, default: V | None = None) -> V | None:
        """Return the value for ``key`` without touching recency or statistics."""
        with self._lock:
            entry = self._data.get(key)
            if entry is None or self._is_expired(entry, self._clock()):
                return default
            return cast(V, entry.value)

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        """Store ``value`` under ``key``, replacing any existing entry.

        ``ttl`` overrides ``default_ttl`` for this entry. Passing a non-positive
        ``ttl`` raises ``ValueError``; passing ``None`` uses the default.
        """
        effective_ttl = self._resolve_ttl(ttl)
        with self._lock:
            now = self._clock()
            expires_at = None if effective_ttl is None else now + effective_ttl
            self._data[key] = _Entry(value=value, expires_at=expires_at)
            self._data.move_to_end(key)
            self._stats.sets += 1
            if len(self._data) > self._max_size:
                # Expired entries are free to drop, so they go before any live entry is evicted.
                self._purge_expired_locked(now)
            while len(self._data) > self._max_size:
                evicted_key, _ = self._data.popitem(last=False)
                self._stats.evictions += 1
                logger.debug("cache evicted least recently used key: %r", evicted_key)

    def get_or_compute(self, key: K, factory: Callable[[], V], ttl: float | None = None) -> V:
        """Return the cached value, or call ``factory`` once, store its result and return it.

        The factory runs outside the lock, so two threads that miss at the same
        moment may both compute the value; the later write wins.
        """
        value = self.get(key, cast(V, _MISSING))
        if value is not _MISSING:
            return cast(V, value)
        computed = factory()
        self.put(key, computed, ttl=ttl)
        return computed

    def delete(self, key: K) -> bool:
        """Remove ``key``. Returns True if a live or expired entry was present."""
        with self._lock:
            return self._data.pop(key, None) is not None

    def purge_expired(self) -> int:
        """Remove every expired entry now and return how many were removed."""
        with self._lock:
            return self._purge_expired_locked(self._clock())

    def keys(self) -> list[K]:
        """Live keys ordered from least to most recently used."""
        with self._lock:
            now = self._clock()
            return [k for k, e in self._data.items() if not self._is_expired(e, now)]

    def ttl_remaining(self, key: K) -> float | None:
        """Seconds until ``key`` expires, or None if it is absent, expired or has no TTL."""
        with self._lock:
            entry = self._data.get(key)
            if entry is None or entry.expires_at is None:
                return None
            now = self._clock()
            if self._is_expired(entry, now):
                return None
            return entry.expires_at - now

    def clear(self) -> None:
        """Drop every entry. Statistics are kept; use ``reset_stats`` to zero them."""
        with self._lock:
            self._data.clear()

    def reset_stats(self) -> None:
        """Zero all usage counters."""
        with self._lock:
            self._stats = CacheStats()

    def _resolve_ttl(self, ttl: float | None) -> float | None:
        if ttl is None:
            return self._default_ttl
        if ttl <= 0:
            raise ValueError(f"ttl must be positive, got {ttl}")
        return ttl

    @staticmethod
    def _is_expired(entry: _Entry, now: float) -> bool:
        return entry.expires_at is not None and now >= entry.expires_at

    def _purge_expired_locked(self, now: float) -> int:
        expired = [k for k, e in self._data.items() if self._is_expired(e, now)]
        for key in expired:
            del self._data[key]
        self._stats.expirations += len(expired)
        return len(expired)
