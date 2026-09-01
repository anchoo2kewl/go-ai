package ai

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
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
	return &Chain{providers: live}
}

// OnFallback registers a callback invoked when a provider fails and the chain
// advances to the next one. It returns the chain for chaining.
func (c *Chain) OnFallback(fn func(provider string, err error)) *Chain {
	c.onFallback = fn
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

	var failures []string

	for i, p := range c.providers {
		resp, err := p.Complete(ctx, req)
		if err == nil {
			resp.Attempts = i + 1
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
		if !shouldFallback(err) {
			return Response{}, err
		}
		if c.onFallback != nil {
			c.onFallback(p.Name(), err)
		}
	}

	return Response{}, fmt.Errorf("ai: every provider failed (%s)", strings.Join(failures, "; "))
}

// shouldFallback reports whether err is worth retrying against another
// provider.
func shouldFallback(err error) bool {
	var pe *providerError
	if errors.As(err, &pe) {
		switch {
		case pe.status == 0:
			// No HTTP status: a transport or decode failure. Another
			// provider may well work.
			return true
		case pe.status == 408 || pe.status == 429:
			return true
		case pe.status >= 500:
			return true
		case pe.status == 401 || pe.status == 402 || pe.status == 403:
			// A bad or unfunded key for this provider says nothing about the
			// next one's, so try it.
			return true
		case pe.status == 404:
			// Usually a retired model id — exactly the case a backup exists
			// for.
			return true
		default:
			// Any other 4xx means this request was rejected on its merits.
			// The backup would reject it identically.
			return false
		}
	}

	// Network-level failures are the clearest case for a fallback.
	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}
	return true
}
