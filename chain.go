package ai

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

// ErrNoProviders is returned by a chain with nothing configured.
var ErrNoProviders = errors.New("ai: no providers configured")

// Chain tries providers in order — primary, then each backup — and returns the
// first success.
//
// It only falls through on failures a different provider might survive:
// transport errors, timeouts, rate limits and server errors. A 4xx that says
// the request itself was wrong is returned immediately, because retrying a
// malformed prompt against the backup key just spends it to get the same
// answer.
type Chain struct {
	providers []Provider
	// onFallback, when set, is called each time a provider fails and the
	// chain moves on — a hook for the app's logging without this package
	// taking a logger dependency.
	onFallback func(provider string, err error)
	// onRetry, when set, is called before each retry of the same provider.
	onRetry func(provider string, attempt int, delay time.Duration, err error)
	// retry governs how hard one provider is tried before moving on.
	retry RetryPolicy
}

// NewChain builds a chain from providers in priority order. Nil entries are
// skipped, so an unconfigured backup slot can be passed straight through.
func NewChain(providers ...Provider) *Chain {
	live := make([]Provider, 0, len(providers))
	for _, p := range providers {
		if p != nil {
			live = append(live, p)
		}
	}
	return &Chain{providers: live, retry: DefaultRetryPolicy()}
}

// OnFallback registers a callback invoked when a provider fails and the chain
// advances to the next one. It returns the chain for chaining.
func (c *Chain) OnFallback(fn func(provider string, err error)) *Chain {
	c.onFallback = fn
	return c
}

// OnRetry registers a callback invoked before each retry of the same provider,
// so a struggling slot is visible rather than showing up only as latency.
func (c *Chain) OnRetry(fn func(provider string, attempt int, delay time.Duration, err error)) *Chain {
	c.onRetry = fn
	return c
}

// WithRetry replaces the retry policy. Pass NoRetry() to try each provider
// exactly once.
func (c *Chain) WithRetry(p RetryPolicy) *Chain {
	c.retry = p
	return c
}

// Len reports how many providers the chain holds.
func (c *Chain) Len() int { return len(c.providers) }

// Names lists the providers in priority order.
func (c *Chain) Names() []string {
	out := make([]string, 0, len(c.providers))
	for _, p := range c.providers {
		out = append(out, p.Name())
	}
	return out
}

// Complete tries each provider in turn.
//
// On total failure it returns an error naming every provider tried and why
// each one failed — debugging a chain from a single wrapped message is
// otherwise guesswork.
func (c *Chain) Complete(ctx context.Context, req Request) (Response, error) {
	if len(c.providers) == 0 {
		return Response{}, ErrNoProviders
	}

	policy := c.retry.normalise()
	var failures []string

	for i, p := range c.providers {
		resp, retries, err := c.tryProvider(ctx, p, req, policy)
		if err == nil {
			resp.Attempts = i + 1
			resp.Retries = retries
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		}

		failures = append(failures, fmt.Sprintf("%s: %v", p.Name(), err))

		// The caller gave up or timed out; a backup would only waste time.
		if ctx.Err() != nil {
			return Response{}, fmt.Errorf("ai: %w", ctx.Err())
		}
		if classify(err) == dispFatal {
			return Response{}, err
		}
		if c.onFallback != nil {
			c.onFallback(p.Name(), err)
		}
	}

	return Response{}, fmt.Errorf("ai: every provider failed (%s)", strings.Join(failures, "; "))
}

// tryProvider runs one provider, retrying it while the failure looks transient.
//
// Returns the number of retries spent, so a caller can see that a slot
// struggled even though the request eventually succeeded.
func (c *Chain) tryProvider(
	ctx context.Context, p Provider, req Request, policy RetryPolicy,
) (Response, int, error) {
	var lastErr error

	for attempt := 0; attempt < policy.MaxAttempts; attempt++ {
		started := time.Now()
		resp, err := p.Complete(ctx, req)
		if err == nil {
			return resp, attempt, nil
		}
		lastErr = err
		spent := time.Since(started)

		// The caller is gone. Stop immediately rather than sleeping on a
		// request nobody is waiting for.
		if ctx.Err() != nil {
			return Response{}, attempt, err
		}
		if attempt == policy.MaxAttempts-1 {
			break
		}
		if classify(err) != dispRetry {
			break
		}

		delay := policy.backoff(attempt)

		// Retry must never starve the fallback.
		//
		// A provider that hangs until its own timeout burns most of the
		// caller's budget in one attempt. Retrying it then consumes the rest,
		// and the chain never reaches a backup that would have answered in a
		// second — which is the entire reason the chain exists. So a retry
		// only happens when the budget can also absorb another attempt after
		// it, using what this attempt cost as the estimate.
		if deadline, ok := ctx.Deadline(); ok {
			remaining := time.Until(deadline)
			if remaining < spent+delay+policy.FallbackReserve {
				break
			}
		}
		// A provider that names an interval knows better than our backoff
		// curve — but only up to a point. Being asked to wait two minutes is
		// the provider telling us to go somewhere else.
		if wanted, ok := retryAfterOf(err); ok {
			if wanted > policy.MaxRetryAfter {
				break
			}
			delay = wanted
		}

		if c.onRetry != nil {
			c.onRetry(p.Name(), attempt+1, delay, err)
		}
		if serr := policy.Sleep(ctx, delay); serr != nil {
			return Response{}, attempt, err
		}
	}

	return Response{}, policy.MaxAttempts - 1, lastErr
}
