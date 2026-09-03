package ai

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// scriptedProvider returns a prepared sequence of outcomes, one per call, so a
// test can describe "fails twice, then answers" directly.
type scriptedProvider struct {
	name    string
	script  []error // nil entry = success
	calls   int
	lastCtx context.Context
}

func (s *scriptedProvider) Name() string { return s.name }

func (s *scriptedProvider) Complete(ctx context.Context, _ Request) (Response, error) {
	s.lastCtx = ctx
	i := s.calls
	s.calls++
	if i < len(s.script) && s.script[i] != nil {
		return Response{}, s.script[i]
	}
	return Response{Text: "answered", Provider: s.name}, nil
}

func fail(status int) error {
	return &providerError{provider: "primary", status: status, message: "boom"}
}

// recordingPolicy is the default policy with sleep replaced by a recorder, so
// the suite exercises the retry loop without spending real backoff on it.
func recordingPolicy(delays *[]time.Duration) RetryPolicy {
	p := DefaultRetryPolicy()
	p.Sleep = func(_ context.Context, d time.Duration) error {
		*delays = append(*delays, d)
		return nil
	}
	return p
}

func TestRetrySucceedsOnThePrimaryAfterTransientFailures(t *testing.T) {
	// The case this whole feature exists for: a 503 from capacity pressure,
	// not an outage. The primary must serve it rather than the chain paying a
	// second vendor for a worse answer.
	primary := &scriptedProvider{name: "primary", script: []error{fail(503), fail(503)}}
	backup := &scriptedProvider{name: "backup"}

	var delays []time.Duration
	resp, err := NewChain(primary, backup).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}

	if resp.Provider != "primary" {
		t.Errorf("answered by %q, want the primary", resp.Provider)
	}
	if resp.Attempts != 1 {
		t.Errorf("Attempts = %d, want 1 — only one provider was involved", resp.Attempts)
	}
	if resp.Retries != 2 {
		t.Errorf("Retries = %d, want 2", resp.Retries)
	}
	if primary.calls != 3 {
		t.Errorf("primary called %d times, want 3", primary.calls)
	}
	if backup.calls != 0 {
		t.Errorf("backup ran %d times; the primary recovered", backup.calls)
	}
	if len(delays) != 2 {
		t.Fatalf("slept %d times, want 2", len(delays))
	}
	// Full jitter puts each wait in (0, base×2^n]; asserting an exact value
	// would be flaky by construction.
	if delays[0] <= 0 || delays[0] > 500*time.Millisecond {
		t.Errorf("first backoff %v, want within (0, 500ms]", delays[0])
	}
	if delays[1] <= 0 || delays[1] > time.Second {
		t.Errorf("second backoff %v, want within (0, 1s]", delays[1])
	}
}

func TestRetryExhaustsThenFallsThrough(t *testing.T) {
	primary := &scriptedProvider{name: "primary", script: []error{fail(500), fail(500), fail(500)}}
	backup := &scriptedProvider{name: "backup"}

	var delays []time.Duration
	resp, err := NewChain(primary, backup).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Provider != "backup" {
		t.Errorf("answered by %q, want the backup once the primary was spent", resp.Provider)
	}
	if primary.calls != 3 {
		t.Errorf("primary called %d times, want its full budget of 3", primary.calls)
	}
	// Two sleeps, not three: nothing should wait after the final attempt.
	if len(delays) != 2 {
		t.Errorf("slept %d times, want 2 — no sleep after the last attempt", len(delays))
	}
}

func TestNoRetryForFailuresRetryingCannotFix(t *testing.T) {
	// A bad key or a retired model id will be exactly as bad in half a second.
	// Retrying them only adds latency to a failure that was never going to
	// resolve, so each must cost precisely one call.
	for _, status := range []int{401, 402, 403, 404} {
		primary := &scriptedProvider{name: "primary", script: []error{fail(status), fail(status), fail(status)}}
		backup := &scriptedProvider{name: "backup"}

		var delays []time.Duration
		resp, err := NewChain(primary, backup).
			WithRetry(recordingPolicy(&delays)).
			Complete(context.Background(), req())
		if err != nil {
			t.Errorf("status %d: %v", status, err)
			continue
		}
		if resp.Provider != "backup" {
			t.Errorf("status %d: answered by %q, want the backup", status, resp.Provider)
		}
		if primary.calls != 1 {
			t.Errorf("status %d: primary called %d times, want 1", status, primary.calls)
		}
		if len(delays) != 0 {
			t.Errorf("status %d: slept %v; nothing here is worth waiting for", status, delays)
		}
	}
}

func TestBadRequestIsNeverRetriedOrPassedOn(t *testing.T) {
	primary := &scriptedProvider{name: "primary", script: []error{fail(400), fail(400)}}
	backup := &scriptedProvider{name: "backup"}

	var delays []time.Duration
	_, err := NewChain(primary, backup).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req())
	if err == nil {
		t.Fatal("expected a 400 to be returned, not absorbed")
	}
	if primary.calls != 1 {
		t.Errorf("primary called %d times, want 1", primary.calls)
	}
	if backup.calls != 0 || len(delays) != 0 {
		t.Errorf("a malformed request must not be retried or passed on (backup=%d, sleeps=%d)",
			backup.calls, len(delays))
	}
}

func TestStatusZeroRetriesOnlyWhenTransient(t *testing.T) {
	// A zero status means both "the connection dropped" and "no API key
	// configured". Only the first is worth a second try.
	cases := []struct {
		name      string
		transient bool
		wantCalls int
	}{
		{"dropped connection", true, 3},
		{"deterministic misconfiguration", false, 1},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := &providerError{provider: "primary", message: "x", transient: tc.transient}
			primary := &scriptedProvider{name: "primary", script: []error{e, e, e}}
			backup := &scriptedProvider{name: "backup"}

			var delays []time.Duration
			if _, err := NewChain(primary, backup).
				WithRetry(recordingPolicy(&delays)).
				Complete(context.Background(), req()); err != nil {
				t.Fatalf("Complete: %v", err)
			}
			if primary.calls != tc.wantCalls {
				t.Errorf("primary called %d times, want %d", primary.calls, tc.wantCalls)
			}
		})
	}
}

func TestRetryAfterIsHonouredUpToTheCap(t *testing.T) {
	// A provider naming an interval knows its own capacity better than our
	// backoff curve does, so a short one replaces the computed delay.
	primary := &scriptedProvider{name: "primary", script: []error{
		&providerError{provider: "primary", status: 429, retryAfter: 5 * time.Second},
	}}

	var delays []time.Duration
	if _, err := NewChain(primary).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req()); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if len(delays) != 1 || delays[0] != 5*time.Second {
		t.Errorf("waited %v, want exactly the 5s the provider asked for", delays)
	}
}

func TestRetryAfterBeyondTheCapFallsThroughInstead(t *testing.T) {
	// Being asked to wait half a minute is the provider telling us to go
	// elsewhere. Stalling the caller for it would be worse than the backup's
	// answer.
	primary := &scriptedProvider{name: "primary", script: []error{
		&providerError{provider: "primary", status: 429, retryAfter: 30 * time.Second},
	}}
	backup := &scriptedProvider{name: "backup"}

	var delays []time.Duration
	resp, err := NewChain(primary, backup).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Provider != "backup" {
		t.Errorf("answered by %q, want the backup", resp.Provider)
	}
	if primary.calls != 1 {
		t.Errorf("primary called %d times, want 1", primary.calls)
	}
	if len(delays) != 0 {
		t.Errorf("waited %v; an over-cap Retry-After must not stall the request", delays)
	}
}

func TestCancellationDuringBackoffStopsImmediately(t *testing.T) {
	// The caller has gone. Neither a further attempt nor the backup is worth
	// anything to anyone.
	ctx, cancel := context.WithCancel(context.Background())
	primary := &scriptedProvider{name: "primary", script: []error{fail(503), fail(503), fail(503)}}
	backup := &scriptedProvider{name: "backup"}

	policy := DefaultRetryPolicy()
	policy.Sleep = func(_ context.Context, _ time.Duration) error {
		cancel() // the caller gives up mid-backoff
		return context.Canceled
	}

	_, err := NewChain(primary, backup).WithRetry(policy).Complete(ctx, req())
	if !errors.Is(err, context.Canceled) {
		t.Errorf("got %v, want a cancellation", err)
	}
	if primary.calls != 1 {
		t.Errorf("primary called %d times; it must stop once the sleep is cut short", primary.calls)
	}
	if backup.calls != 0 {
		t.Error("backup ran after the caller had already given up")
	}
}

func TestOnRetryReportsEachAttempt(t *testing.T) {
	type event struct {
		provider string
		attempt  int
	}
	var seen []event

	primary := &scriptedProvider{name: "primary", script: []error{fail(503), fail(503)}}
	var delays []time.Duration
	chain := NewChain(primary).
		WithRetry(recordingPolicy(&delays)).
		OnRetry(func(p string, attempt int, _ time.Duration, _ error) {
			seen = append(seen, event{p, attempt})
		})

	if _, err := chain.Complete(context.Background(), req()); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	want := []event{{"primary", 1}, {"primary", 2}}
	if len(seen) != len(want) {
		t.Fatalf("callback saw %v, want %v", seen, want)
	}
	for i := range want {
		if seen[i] != want[i] {
			t.Errorf("callback[%d] = %v, want %v", i, seen[i], want[i])
		}
	}
}

func TestBackoffGrowsAndIsCapped(t *testing.T) {
	p := RetryPolicy{BaseDelay: time.Second, MaxDelay: 4 * time.Second}.normalise()

	// Jitter makes exact values meaningless; the ceiling is what matters.
	for n, ceiling := range []time.Duration{time.Second, 2 * time.Second, 4 * time.Second, 4 * time.Second} {
		for i := 0; i < 50; i++ {
			d := p.backoff(n)
			if d <= 0 || d > ceiling {
				t.Fatalf("backoff(%d) = %v, want within (0, %v]", n, d, ceiling)
			}
		}
	}

	// Full jitter is worth having only if it actually varies — without it every
	// caller that hit one outage retries in lockstep.
	first := p.backoff(3)
	varied := false
	for i := 0; i < 50; i++ {
		if p.backoff(3) != first {
			varied = true
			break
		}
	}
	if !varied {
		t.Error("backoff never varied; the jitter is not doing anything")
	}
}

func TestNoRetryPolicyTriesOnce(t *testing.T) {
	primary := &scriptedProvider{name: "primary", script: []error{fail(503), fail(503)}}
	backup := &scriptedProvider{name: "backup"}

	if _, err := NewChain(primary, backup).WithRetry(NoRetry()).Complete(context.Background(), req()); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if primary.calls != 1 {
		t.Errorf("primary called %d times under NoRetry, want 1", primary.calls)
	}
}

func TestRetryOverRealHTTP(t *testing.T) {
	// The stub tests prove the loop; this proves the wire path — that a real
	// 503 response is classified as retryable and the second call is accepted.
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.Header().Set("Content-Type", "application/json")
		if calls == 1 {
			w.Header().Set("Retry-After", "1")
			w.WriteHeader(http.StatusServiceUnavailable)
			_, _ = w.Write([]byte(`{"error":{"message":"overloaded"}}`))
			return
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"recovered"}}],"model":"m"}`))
	}))
	defer srv.Close()

	chain, err := NewChainFromSlots(Slot{Provider: "openai", Model: "m", APIKey: "k", BaseURL: srv.URL})
	if err != nil {
		t.Fatalf("NewChainFromSlots: %v", err)
	}

	var delays []time.Duration
	resp, err := chain.WithRetry(recordingPolicy(&delays)).Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Text != "recovered" {
		t.Errorf("text = %q, want the second response", resp.Text)
	}
	if resp.Retries != 1 || calls != 2 {
		t.Errorf("Retries = %d after %d calls, want 1 after 2", resp.Retries, calls)
	}
	// Proves the header was parsed off a real response, not just a struct field.
	if len(delays) != 1 || delays[0] != time.Second {
		t.Errorf("waited %v, want the 1s from the Retry-After header", delays)
	}
}

func TestRetryFromEnv(t *testing.T) {
	t.Setenv("AI_MAX_ATTEMPTS", "5")
	t.Setenv("AI_RETRY_BASE_MS", "250")
	p := RetryFromEnv("AI")
	if p.MaxAttempts != 5 || p.BaseDelay != 250*time.Millisecond {
		t.Errorf("policy = %+v, want 5 attempts and a 250ms base", p)
	}

	// Nonsense must not disable retry silently; the defaults stand.
	t.Setenv("AI_MAX_ATTEMPTS", "not-a-number")
	t.Setenv("AI_RETRY_BASE_MS", "-1")
	d := DefaultRetryPolicy()
	if got := RetryFromEnv("AI"); got.MaxAttempts != d.MaxAttempts || got.BaseDelay != d.BaseDelay {
		t.Errorf("policy = %+v, want the defaults %+v", got, d)
	}
}

// hangingProvider blocks until its own timeout expires, the way an
// unresponsive endpoint does.
type hangingProvider struct {
	name  string
	hang  time.Duration
	calls int
}

func (h *hangingProvider) Name() string { return h.name }

func (h *hangingProvider) Complete(ctx context.Context, _ Request) (Response, error) {
	h.calls++
	select {
	case <-time.After(h.hang):
		// Its own client timeout fired: a wire-level failure, status 0.
		return Response{}, &providerError{provider: h.name, message: "timeout", transient: true}
	case <-ctx.Done():
		return Response{}, ctx.Err()
	}
}

// A hanging primary must not consume the whole budget on retries. This is the
// production failure it was written for: NVIDIA stopped responding, retry
// burned the caller's three minutes on it, and DeepSeek — which answers in
// under a second — was never reached.
func TestRetryDoesNotStarveTheFallback(t *testing.T) {
	primary := &hangingProvider{name: "primary", hang: 150 * time.Millisecond}
	backup := &stubProvider{name: "backup", text: "answered in no time"}

	// A budget only a little larger than one primary attempt, scaled down from
	// the real 150s attempt inside a 180s budget.
	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()

	policy := DefaultRetryPolicy()
	policy.BaseDelay = time.Millisecond
	policy.FallbackReserve = 20 * time.Millisecond
	policy.Sleep = func(_ context.Context, d time.Duration) error {
		time.Sleep(d)
		return nil
	}

	resp, err := NewChain(primary, backup).WithRetry(policy).Complete(ctx, req())
	if err != nil {
		t.Fatalf("the chain failed entirely instead of falling back: %v", err)
	}
	if resp.Provider != "backup" {
		t.Errorf("answered by %q, want the backup", resp.Provider)
	}
	// One attempt is all the budget allowed. Retrying would have spent the
	// remainder and left nothing for the backup.
	if primary.calls != 1 {
		t.Errorf("primary was called %d times; the budget only had room for 1", primary.calls)
	}
}

func TestRetryStillHappensWhenTheBudgetAllowsIt(t *testing.T) {
	// The reserve must not disable retry outright — a fast, transient failure
	// inside a generous budget should still be retried.
	primary := &scriptedProvider{name: "primary", script: []error{fail(503), fail(503)}}

	ctx, cancel := context.WithTimeout(context.Background(), time.Hour)
	defer cancel()

	var delays []time.Duration
	resp, err := NewChain(primary).WithRetry(recordingPolicy(&delays)).Complete(ctx, req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Retries != 2 {
		t.Errorf("Retries = %d, want 2 — a large budget should permit retry", resp.Retries)
	}
}

func TestNoDeadlineStillRetries(t *testing.T) {
	// A caller with no deadline has no budget to protect, so the reserve
	// cannot be allowed to suppress retry.
	primary := &scriptedProvider{name: "primary", script: []error{fail(503)}}

	var delays []time.Duration
	resp, err := NewChain(primary).
		WithRetry(recordingPolicy(&delays)).
		Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Retries != 1 {
		t.Errorf("Retries = %d, want 1", resp.Retries)
	}
}
