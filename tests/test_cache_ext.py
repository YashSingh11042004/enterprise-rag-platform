"""Tests for backend/cache: the TTL-aware LRU cache and the semantic answer cache.

Expiry is driven by a fake clock so no test sleeps.
"""
import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from cache.lru import CacheStats, LRUCache  # noqa: E402
from cache.semantic_cache import (  # noqa: E402
    BagOfWordsVectorizer,
    SemanticCache,
    cosine_similarity,
    normalize_query,
    tokenize,
)


class FakeClock:
    """Manually advanced clock used in place of time.monotonic."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# ---------------------------------------------------------------- LRU eviction


def test_lru_evicts_least_recently_used_first():
    cache = LRUCache[str, int](max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)  # "a" is the oldest and must go
    assert "a" not in cache
    assert cache.get("b") == 2
    assert cache.get("c") == 3
    assert cache.stats.evictions == 1


def test_lru_get_refreshes_recency():
    cache = LRUCache[str, int](max_size=3)
    for key, value in (("a", 1), ("b", 2), ("c", 3)):
        cache.put(key, value)
    assert cache.get("a") == 1  # "a" is now the most recent; "b" is the oldest
    cache.put("d", 4)
    assert cache.keys() == ["c", "a", "d"]


def test_lru_peek_does_not_change_order_or_stats():
    cache = LRUCache[str, int](max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.peek("a") == 1
    cache.put("c", 3)  # "a" was not refreshed by peek, so it is evicted
    assert cache.keys() == ["b", "c"]
    assert cache.stats.hits == 0 and cache.stats.misses == 0


def test_lru_overwrite_updates_value_without_growing():
    cache = LRUCache[str, str](max_size=2)
    cache.put("k", "old")
    cache.put("k", "new")
    assert len(cache) == 1
    assert cache.get("k") == "new"
    assert cache.stats.evictions == 0


def test_lru_stats_track_hits_misses_and_hit_rate():
    cache = LRUCache[str, int](max_size=4)
    cache.put("x", 10)
    assert cache.get("x") == 10
    assert cache.get("missing") is None
    assert cache.get("missing", default=-1) == -1
    stats = cache.stats
    assert isinstance(stats, CacheStats)
    assert (stats.hits, stats.misses, stats.lookups) == (1, 2, 3)
    assert stats.hit_rate == pytest.approx(1 / 3)
    assert stats.to_dict()["sets"] == 1


def test_cache_stats_hit_rate_is_zero_before_any_lookup():
    assert CacheStats().hit_rate == 0.0


def test_lru_stats_snapshot_is_independent():
    cache = LRUCache[str, int](max_size=2)
    snapshot = cache.stats
    cache.put("a", 1)
    cache.get("a")
    assert snapshot.hits == 0
    assert cache.stats.hits == 1


def test_lru_reset_stats_and_clear():
    cache = LRUCache[str, int](max_size=2)
    cache.put("a", 1)
    cache.get("a")
    cache.reset_stats()
    assert cache.stats.hits == 0 and cache.stats.sets == 0
    cache.clear()
    assert len(cache) == 0


def test_lru_delete_reports_presence():
    cache = LRUCache[str, int](max_size=2)
    cache.put("a", 1)
    assert cache.delete("a") is True
    assert cache.delete("a") is False


def test_lru_get_or_compute_calls_factory_once():
    cache = LRUCache[str, int](max_size=2)
    calls = []

    def factory():
        calls.append(1)
        return 42

    assert cache.get_or_compute("answer", factory) == 42
    assert cache.get_or_compute("answer", factory) == 42
    assert len(calls) == 1


def test_lru_get_or_compute_caches_none_values():
    cache = LRUCache[str, object](max_size=2)
    calls = []
    cache.get_or_compute("k", lambda: calls.append(1))
    cache.get_or_compute("k", lambda: calls.append(1))
    assert len(calls) == 1


@pytest.mark.parametrize("max_size", [0, -3])
def test_lru_rejects_non_positive_capacity(max_size):
    with pytest.raises(ValueError):
        LRUCache(max_size=max_size)


def test_lru_rejects_bad_default_ttl_and_per_entry_ttl():
    with pytest.raises(ValueError):
        LRUCache(max_size=1, default_ttl=0)
    cache = LRUCache[str, int](max_size=1)
    with pytest.raises(ValueError):
        cache.put("a", 1, ttl=-1)


# ---------------------------------------------------------------- LRU TTL


def test_lru_entry_expires_after_default_ttl():
    clock = FakeClock()
    cache = LRUCache[str, str](max_size=4, default_ttl=10, clock=clock)
    cache.put("doc", "text")
    clock.advance(9.9)
    assert cache.get("doc") == "text"
    clock.advance(0.1)  # exactly at expiry the entry is gone
    assert cache.get("doc") is None
    stats = cache.stats
    assert stats.expirations == 1
    assert stats.evictions == 0


def test_lru_expired_entry_is_not_reported_as_contained():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, default_ttl=5, clock=clock)
    cache.put("k", 1)
    clock.advance(6)
    assert "k" not in cache
    assert cache.peek("k") is None


def test_lru_per_entry_ttl_overrides_default():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=4, default_ttl=100, clock=clock)
    cache.put("short", 1, ttl=2)
    cache.put("long", 2)
    clock.advance(3)
    assert cache.get("short") is None
    assert cache.get("long") == 2


def test_lru_entries_without_ttl_never_expire():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, clock=clock)
    cache.put("forever", 1)
    clock.advance(10_000_000)
    assert cache.get("forever") == 1
    assert cache.ttl_remaining("forever") is None


def test_lru_ttl_remaining_counts_down():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, default_ttl=30, clock=clock)
    cache.put("k", 1)
    clock.advance(12)
    assert cache.ttl_remaining("k") == pytest.approx(18)
    assert cache.ttl_remaining("unknown") is None


def test_lru_len_and_keys_ignore_expired_entries():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=5, clock=clock)
    cache.put("a", 1, ttl=1)
    cache.put("b", 2, ttl=50)
    clock.advance(2)
    assert len(cache) == 1
    assert cache.keys() == ["b"]
    assert cache.stats.expirations == 1


def test_lru_purge_expired_returns_count():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=5, clock=clock)
    for i in range(4):
        cache.put(str(i), i, ttl=5 if i % 2 else 50)
    clock.advance(10)
    assert cache.purge_expired() == 2
    assert sorted(cache.keys()) == ["0", "2"]


def test_lru_expired_entries_make_room_before_live_ones_are_evicted():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, clock=clock)
    cache.put("old", 1, ttl=5)
    cache.put("live", 2)
    clock.advance(6)
    cache.put("new", 3)  # "old" has expired, so "live" must survive
    assert cache.keys() == ["live", "new"]
    assert cache.stats.evictions == 0
    assert cache.stats.expirations == 1


def test_lru_get_or_compute_recomputes_after_expiry():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, default_ttl=5, clock=clock)
    counter = iter(range(100))
    assert cache.get_or_compute("k", lambda: next(counter)) == 0
    clock.advance(6)
    assert cache.get_or_compute("k", lambda: next(counter)) == 1


def test_lru_concurrent_writers_respect_capacity():
    cache = LRUCache[int, int](max_size=50)
    errors: list[BaseException] = []

    def worker(offset: int) -> None:
        try:
            for i in range(500):
                cache.put(offset * 1000 + i, i)
                cache.get(offset * 1000 + i - 1)
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert len(cache) <= 50
    assert cache.stats.sets == 2000


# ---------------------------------------------------------------- vectorizer


def test_tokenize_drops_stopwords_but_falls_back_when_all_are_stopwords():
    assert tokenize("What is the capital of France?") == ["capital", "france"]
    assert tokenize("what is the") == ["what", "is", "the"]
    assert tokenize("Keep THE word", drop_stopwords=False) == ["keep", "the", "word"]


def test_vectorizer_is_stable_across_instances_and_unit_length():
    first = BagOfWordsVectorizer(dimensions=256).vectorize("Reset the password for the admin account")
    second = BagOfWordsVectorizer(dimensions=256).vectorize("Reset the password for the admin account")
    assert first == second
    norm = sum(w * w for w in first.values()) ** 0.5
    assert norm == pytest.approx(1.0)


def test_vectorizer_returns_empty_vector_for_punctuation_only():
    assert BagOfWordsVectorizer().vectorize("?!... --") == {}


def test_vectorizer_bucket_indices_stay_in_range():
    vec = BagOfWordsVectorizer(dimensions=8).vectorize("alpha beta gamma delta epsilon zeta")
    assert vec and all(0 <= index < 8 for index in vec)


def test_vectorizer_bigrams_separate_reordered_phrases():
    unigram = BagOfWordsVectorizer(dimensions=4096)
    bigram = BagOfWordsVectorizer(dimensions=4096, use_bigrams=True)
    a, b = "dog bites man", "man bites dog"
    assert cosine_similarity(unigram.vectorize(a), unigram.vectorize(b)) == pytest.approx(1.0)
    assert cosine_similarity(bigram.vectorize(a), bigram.vectorize(b)) < 0.9


def test_vectorizer_rejects_tiny_dimensions():
    with pytest.raises(ValueError):
        BagOfWordsVectorizer(dimensions=1)


def test_cosine_similarity_edge_cases():
    assert cosine_similarity({}, {1: 1.0}) == 0.0
    assert cosine_similarity({1: 1.0}, {2: 1.0}) == 0.0
    assert cosine_similarity({1: 1.0}, {1: 1.0}) == pytest.approx(1.0)
    assert cosine_similarity({1: 3.0, 2: 4.0}, {1: 3.0, 2: 4.0}) == pytest.approx(1.0)


def test_normalize_query_collapses_whitespace_and_case():
    assert normalize_query("  How   DO I\treset ") == "how do i reset"


# ---------------------------------------------------------------- semantic cache


def make_cache(**kwargs):
    kwargs.setdefault("threshold", 0.6)
    kwargs.setdefault("clock", FakeClock())
    return SemanticCache(**kwargs)


def test_semantic_hit_above_threshold_returns_cached_answer():
    cache = make_cache(threshold=0.6)
    cache.put("How do I reset my password?", "Use the Forgot password link.",
              sources=["doc-1#p2"], document_ids=["auth-guide"], tags=["auth"])
    hit = cache.lookup("how can I reset my password")
    assert hit is not None
    assert hit.answer == "Use the Forgot password link."
    assert hit.cached_query == "How do I reset my password?"
    assert 0.6 <= hit.similarity <= 1.0
    assert hit.sources == ("doc-1#p2",)
    assert hit.document_ids == frozenset({"auth-guide"})


def test_semantic_miss_below_threshold():
    cache = make_cache(threshold=0.6)
    cache.put("How do I reset my password?", "Use the Forgot password link.")
    assert cache.lookup("what is the weather in Paris today") is None
    assert cache.stats.misses == 1


def test_semantic_threshold_one_requires_identical_normalised_query():
    cache = make_cache(threshold=1.0)
    cache.put("Reset password steps", "Open settings.")
    assert cache.lookup("  reset   PASSWORD steps ") is not None
    assert cache.lookup("reset password steps please") is None


def test_semantic_exact_duplicate_query_replaces_answer_without_growing():
    cache = make_cache()
    cache.put("Opening hours?", "9 to 5")
    cache.put("opening   hours?", "10 to 6")
    assert len(cache) == 1
    assert cache.lookup("opening hours?").answer == "10 to 6"


def test_semantic_lookup_prefers_the_most_similar_entry():
    cache = make_cache(threshold=0.3)
    cache.put("refund policy for damaged goods", "Refunds within 30 days.")
    cache.put("shipping cost to canada", "Flat rate 12 dollars.")
    hit = cache.lookup("refund policy for goods")
    assert hit.answer == "Refunds within 30 days."


def test_semantic_rejects_invalid_inputs():
    cache = make_cache()
    with pytest.raises(ValueError):
        cache.put("   ", "answer")
    with pytest.raises(ValueError):
        cache.put("question?", "  ")
    with pytest.raises(ValueError):
        cache.put("???", "answer")  # no letters or digits to index
    with pytest.raises(ValueError):
        cache.put("question?", "answer", tags=["  "])
    with pytest.raises(ValueError):
        cache.put("question?", "answer", ttl=0)
    with pytest.raises(ValueError):
        SemanticCache(threshold=0.0)
    with pytest.raises(ValueError):
        SemanticCache(threshold=1.5)
    with pytest.raises(ValueError):
        SemanticCache(max_entries=0)


def test_semantic_empty_query_lookup_is_a_miss():
    cache = make_cache()
    cache.put("question about pricing", "Ten dollars.")
    assert cache.lookup("   ") is None
    assert cache.stats.lookups == 1 and cache.stats.misses == 1


def test_semantic_invalidate_document_removes_only_dependent_answers():
    cache = make_cache(threshold=0.5)
    cache.put("pricing for the basic plan", "Ten dollars.", document_ids=["pricing-doc"])
    cache.put("pricing for the premium plan", "Forty dollars.", document_ids=["pricing-doc", "faq"])
    cache.put("holiday closing dates", "Closed on Dec 25.", document_ids=["calendar"])
    assert cache.invalidate_document("pricing-doc") == 2
    assert len(cache) == 1
    assert cache.lookup("holiday closing dates") is not None
    assert cache.lookup("pricing for the basic plan") is None


def test_semantic_invalidate_documents_counts_distinct_answers():
    cache = make_cache()
    cache.put("alpha question here", "A", document_ids=["d1"])
    cache.put("beta question here", "B", document_ids=["d2"])
    assert cache.invalidate_documents(["d1", "d2", "d2"]) == 2
    assert len(cache) == 0


def test_semantic_invalidate_by_tag_is_case_insensitive_and_targeted():
    cache = make_cache()
    cache.put("billing address change", "Use the billing page.", tags=["Billing", "account"])
    cache.put("invoice download format", "PDF.", tags=["billing"])
    cache.put("delete my account", "Contact support.", tags=["account"])
    assert cache.tags() == ["account", "billing"]
    assert cache.invalidate_tag("BILLING") == 2
    assert cache.tags() == ["account"]
    assert len(cache) == 1
    assert cache.stats.invalidations == 2


def test_semantic_invalidate_where_uses_predicate():
    cache = make_cache()
    cache.put("question one here", "one", sources=["s-old"])
    cache.put("question two here", "two", sources=["s-new"])
    removed = cache.invalidate_where(lambda hit: "s-old" in hit.sources)
    assert removed == 1
    assert cache.lookup("question two here").answer == "two"


def test_semantic_ttl_expiry_with_fake_clock():
    clock = FakeClock()
    cache = SemanticCache(threshold=0.5, default_ttl=60, clock=clock)
    cache.put("when does the library open", "At nine.")
    clock.advance(59)
    assert cache.lookup("when does the library open") is not None
    clock.advance(2)
    assert cache.lookup("when does the library open") is None
    assert cache.stats.expirations == 1


def test_semantic_per_answer_ttl_overrides_default():
    clock = FakeClock()
    cache = SemanticCache(threshold=0.5, default_ttl=1000, clock=clock)
    cache.put("flash sale price today", "Half price.", ttl=5)
    cache.put("store opening hours today", "Nine to five.")
    clock.advance(10)
    assert len(cache) == 1
    assert cache.lookup("store opening hours today") is not None


def test_semantic_capacity_evicts_least_recently_used_answer():
    cache = make_cache(max_entries=2, threshold=0.99)
    cache.put("first unique question alpha", "A")
    cache.put("second unique question beta", "B")
    assert cache.lookup("first unique question alpha") is not None  # refresh A
    cache.put("third unique question gamma", "C")  # B is least recently used
    assert cache.lookup("second unique question beta") is None
    assert cache.lookup("first unique question alpha") is not None
    assert cache.stats.evictions == 1


def test_semantic_stats_and_to_dict():
    cache = make_cache(threshold=0.5)
    cache.put("reset the router", "Hold the button.")
    cache.lookup("reset the router please")
    cache.lookup("completely different topic about trains")
    stats = cache.stats
    assert (stats.lookups, stats.hits, stats.misses, stats.stores) == (2, 1, 1, 1)
    assert stats.hit_rate == pytest.approx(0.5)
    assert stats.to_dict()["hit_rate"] == pytest.approx(0.5)


def test_semantic_clear_keeps_stats():
    cache = make_cache()
    cache.put("question for clearing", "yes", tags=["t"])
    cache.clear()
    assert len(cache) == 0
    assert cache.tags() == []
    assert cache.stats.stores == 1


def test_semantic_stats_returns_copy():
    cache = make_cache()
    snapshot = cache.stats
    cache.put("another question here", "answer")
    assert snapshot.stores == 0
    assert cache.stats.stores == 1


# ---------------------------------------------------------------- additional coverage


def test_lru_properties_and_reuse_after_clear():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=3, default_ttl=20, clock=clock)
    assert cache.max_size == 3 and cache.default_ttl == 20
    cache.put("a", 1)
    cache.put("b", 2)
    cache.clear()
    assert cache.keys() == []
    cache.put("c", 3)
    assert cache.keys() == ["c"]
    assert cache.stats.sets == 3


def test_lru_get_or_compute_honours_per_call_ttl():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, clock=clock)
    counter = iter(range(10))
    assert cache.get_or_compute("k", lambda: next(counter), ttl=3) == 0
    clock.advance(4)
    assert cache.get_or_compute("k", lambda: next(counter), ttl=3) == 1
    assert cache.stats.expirations == 1


def test_lru_ttl_remaining_is_none_once_expired():
    clock = FakeClock()
    cache = LRUCache[str, int](max_size=2, clock=clock)
    cache.put("k", 1, ttl=5)
    clock.advance(5)
    assert cache.ttl_remaining("k") is None


def test_cache_stats_to_dict_reports_derived_values():
    stats = CacheStats(hits=3, misses=1, evictions=2, expirations=1, sets=4)
    data = stats.to_dict()
    assert data["lookups"] == 4
    assert data["hit_rate"] == 0.75
    assert data["evictions"] == 2 and data["expirations"] == 1


def test_vectorizer_keeps_function_words_when_asked():
    keep = BagOfWordsVectorizer(dimensions=512, drop_stopwords=False)
    drop = BagOfWordsVectorizer(dimensions=512, drop_stopwords=True)
    assert len(keep.vectorize("the cat and the hat")) > len(drop.vectorize("the cat and the hat"))


def test_semantic_put_trims_labels_and_exposes_them_on_hit():
    cache = make_cache(threshold=0.5)
    cache.put("refund timeline for orders", "Ten days.",
              sources=["  s1 ", "", "s2"], document_ids=[" doc-9 "], tags=[" Returns ", "returns"])
    hit = cache.lookup("refund timeline for orders")
    assert hit.sources == ("s1", "s2")
    assert hit.tags == frozenset({"returns"})
    assert hit.document_ids == frozenset({"doc-9"})
    assert cache.invalidate_document("doc-9") == 1


def test_semantic_replacing_an_answer_moves_its_index_entries():
    cache = make_cache()
    cache.put("shipping fee for europe", "Fifteen.", document_ids=["old-doc"], tags=["old"])
    cache.put("shipping fee for europe", "Twenty.", document_ids=["new-doc"], tags=["new"])
    assert cache.invalidate_document("old-doc") == 0
    assert cache.tags() == ["new"]
    assert cache.lookup("shipping fee for europe").answer == "Twenty."
    assert cache.invalidate_document("new-doc") == 1


def test_semantic_lookup_after_clear_is_a_miss():
    cache = make_cache(threshold=0.5)
    cache.put("opening times for the museum", "Ten to four.")
    cache.clear()
    assert cache.lookup("opening times for the museum") is None
    assert cache.stats.misses == 1


def test_semantic_stats_dict_reports_evictions_and_zero_hit_rate():
    cache = make_cache(max_entries=1, threshold=0.9)
    cache.put("first topic question", "A", document_ids=["d"])
    cache.put("second topic question", "B")  # evicts the first answer
    assert cache.invalidate_tag("missing") == 0
    data = cache.stats.to_dict()
    assert data["evictions"] == 1 and data["invalidations"] == 0
    assert data["stores"] == 2 and data["hit_rate"] == 0.0
