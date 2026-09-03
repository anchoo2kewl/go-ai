package ai

import (
	"context"
	"errors"
	"math/rand"
	"time"
)

// RetryPolicy controls how hard one provider is tried before the chain gives
// up on it and moves to the next.
//
// Retry exists because "this provider failed" and "this provider is gone" are
// different things. A 503 under load, a rate limit, a dropped connection — all
// are usually over in a second or two, and falling through on them abandons
// the model the user chose to pay a different vendor for a worse answer.
type RetryPolicy struct {
	// MaxAttempts is the total number of tries per provider, including the
	// first. 1 disables retry.
	MaxAttempts int
	// BaseDelay is the first backoff interval; each retry doubles it.
	BaseDelay time.Duration
	// MaxDelay caps a single backoff interval.
	MaxDelay time.Duration
	// MaxRetryAfter caps how long a provider's Retry-After header is honoured.
	// Beyond it the chain falls through rather than stalling the request: a
	// provider asking for two minutes is telling you to go elsewhere.
	MaxRetryAfter time.Duration
	// FallbackReserve is the time kept back for the providers that have not
	// been tried yet.
	//
	// It exists because retry and fallback compete for one budget. A provider
	// that hangs to its own timeout can spend nearly all of it in a single
	// attempt; without a reserve, retrying that provider consumes the
	// remainder and the chain never reaches a backup that would have answered
	// immediately. Zero uses DefaultFallbackReserve.
	FallbackReserve time.Duration
	// Sleep waits for d or until ctx is done, whichever comes first. Nil means
	// a real sleep. Injectable so tests do not sit through backoff.
	Sleep func(ctx context.Context, d time.Duration) error
}

// DefaultFallbackReserve is how much of the budget is held back for untried
// providers. Enough for a healthy provider to answer a normal request.
const DefaultFallbackReserve = 20 * time.Second

// DefaultRetryPolicy is a brief retry, then move on: three attempts with
// roughly 0.5s and 2s of backoff, so a provider blip costs a few seconds
// rather than the whole request.
func DefaultRetryPolicy() RetryPolicy {
	return RetryPolicy{
		MaxAttempts:     3,
		BaseDelay:       500 * time.Millisecond,
		MaxDelay:        4 * time.Second,
		MaxRetryAfter:   20 * time.Second,
		FallbackReserve: DefaultFallbackReserve,
	}
}

// NoRetry tries each provider exactly once.
func NoRetry() RetryPolicy { return RetryPolicy{MaxAttempts: 1} }

// normalise fills in anything a caller left zeroed, so a partially specified
// policy behaves sensibly rather than spinning with no delay.
func (p RetryPolicy) normalise() RetryPolicy {
	if p.MaxAttempts < 1 {
		p.MaxAttempts = 1
	}
	if p.BaseDelay <= 0 {
		p.BaseDelay = 500 * time.Millisecond
	}
	if p.MaxDelay <= 0 {
		p.MaxDelay = 4 * time.Second
	}
	if p.MaxRetryAfter <= 0 {
		p.MaxRetryAfter = 20 * time.Second
	}
	if p.FallbackReserve <= 0 {
		p.FallbackReserve = DefaultFallbackReserve
	}
	if p.Sleep == nil {
		p.Sleep = sleepCtx
	}
	return p
}

// backoff returns the wait before attempt n (0-based: n=0 is the wait after
// the first failure).
//
// Exponential with full jitter. The jitter matters more than it looks: without
// it, every caller that hit the same outage retries in lockstep and arrives
// together the moment the provider comes back.
func (p RetryPolicy) backoff(n int) time.Duration {
	d := p.BaseDelay
	for i := 0; i < n && d < p.MaxDelay; i++ {
		d *= 2
	}
	if d > p.MaxDelay {
		d = p.MaxDelay
	}
	if d <= 0 {
		return 0
	}
	// Full jitter: anywhere in (0, d].
	return time.Duration(rand.Int63n(int64(d))) + 1
}

// sleepCtx waits for d, or returns early if ctx finishes first.
func sleepCtx(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// disposition is what to do about a failed attempt.
type disposition int

const (
	// dispRetry: plausibly transient — try the same provider again.
	dispRetry disposition = iota
	// dispFallThrough: this provider cannot serve it, but another might.
	dispFallThrough
	// dispFatal: the request itself was rejected; nobody will accept it.
	dispFatal
)

// classify decides what a failure means.
//
// The three-way split is the point. Retrying a bad key or a retired model id
// only adds latency to a failure that was never going to resolve, so those
// fall through immediately; retrying a malformed request wastes a second key
// to receive the same rejection, so those stop entirely.
func classify(err error) disposition {
	var pe *providerError
	if errors.As(err, &pe) {
		switch {
		case pe.status == 0:
			// A zero status covers both a dropped connection and a
			// deterministic mistake like "no API key configured". Only the
			// wire-level sites mark themselves transient; everything else
			// would fail identically on a second try, so move on instead.
			if pe.transient {
				return dispRetry
			}
			return dispFallThrough
		case pe.status == 408 || pe.status == 429:
			return dispRetry
		case pe.status >= 500:
			return dispRetry
		case pe.status == 401 || pe.status == 402 || pe.status == 403:
			// A bad or unfunded key will still be bad in half a second, but
			// says nothing about the next provider's key.
			return dispFallThrough
		case pe.status == 404:
			// Usually a retired model id — the case a backup exists for, and
			// one no amount of waiting fixes.
			return dispFallThrough
		default:
			// Any other 4xx: the request was rejected on its merits.
			return dispFatal
		}
	}

	// Anything that is not a providerError came from below the HTTP layer —
	// a dialler, a TLS handshake, a closed connection. Those are the clearest
	// case for trying again.
	return dispRetry
}

// retryAfterOf returns the delay a provider asked for, and whether it gave one.
func retryAfterOf(err error) (time.Duration, bool) {
	var pe *providerError
	if errors.As(err, &pe) && pe.retryAfter > 0 {
		return pe.retryAfter, true
	}
	return 0, false
}
