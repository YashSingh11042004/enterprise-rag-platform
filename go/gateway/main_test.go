package main

import (
	"net/http"
	"testing"
	"time"
)

// ───────────────────────── circuit breaker ─────────────────────────

func TestCircuitBreakerOpensAfterThreshold(t *testing.T) {
	cb := newCircuitBreaker(3, time.Minute)
	cb.recordFailure()
	cb.recordFailure()
	if cb.status() != "closed" || !cb.allow() {
		t.Fatalf("expected closed and allowing below threshold, got %s", cb.status())
	}
	cb.recordFailure()
	if cb.status() != "open" {
		t.Fatalf("expected open at threshold, got %s", cb.status())
	}
	if cb.allow() {
		t.Fatal("open circuit should reject requests")
	}
}

func TestCircuitBreakerSuccessResetsFailureCount(t *testing.T) {
	cb := newCircuitBreaker(2, time.Minute)
	cb.recordFailure()
	cb.recordSuccess()
	cb.recordFailure()
	if cb.status() != "closed" {
		t.Fatalf("a success should reset the count, got %s", cb.status())
	}
}

func TestCircuitBreakerHalfOpensAfterResetAndClosesOnSuccess(t *testing.T) {
	cb := newCircuitBreaker(1, 20*time.Millisecond)
	cb.recordFailure()
	if cb.allow() {
		t.Fatal("expected open circuit to reject before reset time")
	}
	time.Sleep(30 * time.Millisecond)
	if !cb.allow() {
		t.Fatal("expected a probe to be allowed after the reset time")
	}
	if cb.status() != "half-open" {
		t.Fatalf("expected half-open, got %s", cb.status())
	}
	cb.recordSuccess()
	if cb.status() != "closed" || !cb.allow() {
		t.Fatalf("expected closed after success, got %s", cb.status())
	}
}

func TestCircuitBreakerReopensWhenProbeFails(t *testing.T) {
	cb := newCircuitBreaker(1, 20*time.Millisecond)
	cb.recordFailure()
	time.Sleep(30 * time.Millisecond)
	cb.allow() // moves to half-open
	cb.recordFailure()
	if cb.status() != "open" {
		t.Fatalf("expected open after failed probe, got %s", cb.status())
	}
}

// ───────────────────────── rate limiter ────────────────────────────

func TestRateLimiterRejectsOnceBucketIsEmpty(t *testing.T) {
	rl := newRateLimiter(1) // burst of 2 tokens, refilling at 1 per second
	if !rl.allow("10.0.0.1") || !rl.allow("10.0.0.1") {
		t.Fatal("expected the first two requests to fit in the burst")
	}
	if rl.allow("10.0.0.1") {
		t.Fatal("expected the third request to be rejected")
	}
}

func TestRateLimiterTracksIPsIndependently(t *testing.T) {
	rl := newRateLimiter(1)
	rl.allow("10.0.0.1")
	rl.allow("10.0.0.1")
	if rl.allow("10.0.0.1") {
		t.Fatal("expected first IP to be rate limited")
	}
	if !rl.allow("10.0.0.2") {
		t.Fatal("expected a different IP to still be allowed")
	}
}

func TestRateLimiterZeroMeansUnlimited(t *testing.T) {
	rl := newRateLimiter(0)
	for i := 0; i < 1000; i++ {
		if !rl.allow("10.0.0.1") {
			t.Fatalf("request %d rejected with unlimited rate", i)
		}
	}
}

func TestRateLimiterRefillsOverTime(t *testing.T) {
	rl := newRateLimiter(10) // burst of 20 tokens, refilling at 10 per second
	for i := 0; i < 20; i++ {
		rl.allow("10.0.0.1")
	}
	if rl.allow("10.0.0.1") {
		t.Fatal("expected the bucket to be empty after the burst")
	}
	time.Sleep(150 * time.Millisecond) // about 1.5 tokens refill
	if !rl.allow("10.0.0.1") {
		t.Fatal("expected a token to refill after waiting")
	}
}

// ───────────────────────── response cache ──────────────────────────

func TestCacheReturnsStoredEntryBeforeTTL(t *testing.T) {
	c := newCache(time.Minute)
	c.set("k", &cacheEntry{body: []byte("hi"), status: http.StatusOK, headers: http.Header{}})
	e, ok := c.get("k")
	if !ok || string(e.body) != "hi" || e.status != http.StatusOK {
		t.Fatalf("expected stored entry, got ok=%v entry=%+v", ok, e)
	}
	if c.hits.Load() != 1 || c.misses.Load() != 0 {
		t.Fatalf("expected 1 hit and 0 misses, got %d and %d", c.hits.Load(), c.misses.Load())
	}
}

func TestCacheMissesUnknownKey(t *testing.T) {
	c := newCache(time.Minute)
	if _, ok := c.get("missing"); ok {
		t.Fatal("expected a miss for an unknown key")
	}
	if c.misses.Load() != 1 {
		t.Fatalf("expected 1 miss, got %d", c.misses.Load())
	}
}

func TestCacheEntryExpiresAfterTTL(t *testing.T) {
	c := newCache(20 * time.Millisecond)
	c.set("k", &cacheEntry{body: []byte("hi"), status: http.StatusOK, headers: http.Header{}})
	time.Sleep(30 * time.Millisecond)
	if _, ok := c.get("k"); ok {
		t.Fatal("expected entry to expire after its TTL")
	}
}

func TestCacheDisabledWhenTTLIsZero(t *testing.T) {
	c := newCache(0)
	c.set("k", &cacheEntry{body: []byte("hi"), status: http.StatusOK, headers: http.Header{}})
	if _, ok := c.get("k"); ok {
		t.Fatal("expected nothing to be stored when the TTL is zero")
	}
}
