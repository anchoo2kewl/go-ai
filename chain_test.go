package ai

import (
	"context"
	"errors"
	"strings"
	"testing"
)

// stubProvider stands in for a real backend so the chain's decisions can be
// tested without a network.
type stubProvider struct {
	name  string
	err   error
	text  string
	calls int
}

func (s *stubProvider) Name() string { return s.name }

func (s *stubProvider) Complete(_ context.Context, _ Request) (Response, error) {
	s.calls++
	if s.err != nil {
		return Response{}, s.err
	}
	return Response{Text: s.text, Provider: s.name}, nil
}

func req() Request {
	return Request{Messages: []Message{UserText("hi")}, MaxTokens: 100}
}

func TestChainUsesPrimaryWhenItSucceeds(t *testing.T) {
	primary := &stubProvider{name: "primary", text: "ok"}
	backup := &stubProvider{name: "backup", text: "should not be used"}

	resp, err := NewChain(primary, backup).Complete(context.Background(), req())
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Text != "ok" || resp.Provider != "primary" {
		t.Errorf("got %q from %q, want ok from primary", resp.Text, resp.Provider)
	}
	if resp.Attempts != 1 {
		t.Errorf("Attempts = %d, want 1", resp.Attempts)
	}
	if backup.calls != 0 {
		t.Errorf("backup was called %d times; it should not run when the primary works", backup.calls)
	}
}

func TestChainFallsThroughOnRetryableErrors(t *testing.T) {
	// Every status here says "this provider could not serve it", not "this
	// request was wrong" — so a different provider is worth trying.
	for _, status := range []int{0, 408, 429, 500, 502, 503, 401, 403, 404} {
		primary := &stubProvider{name: "primary", err: &providerError{provider: "primary", status: status, message: "nope"}}
		backup := &stubProvider{name: "backup", text: "rescued"}

		// NoRetry: this test is about which provider answers, not how hard
		// each one is tried. Retry is covered in retry_test.go.
		resp, err := NewChain(primary, backup).WithRetry(NoRetry()).Complete(context.Background(), req())
		if err != nil {
			t.Errorf("status %d: expected the backup to serve it, got %v", status, err)
			continue
		}
		if resp.Text != "rescued" {
			t.Errorf("status %d: got %q, want the backup's answer", status, resp.Text)
		}
		if resp.Attempts != 2 {
			t.Errorf("status %d: Attempts = %d, want 2", status, resp.Attempts)
		}
	}
}

func TestChainDoesNotFallThroughOnBadRequest(t *testing.T) {
	// A 400 means the request itself was rejected. Retrying it against the
	// backup key buys the same answer at twice the price.
	for _, status := range []int{400, 413, 422} {
		primary := &stubProvider{name: "primary", err: &providerError{provider: "primary", status: status, message: "bad request"}}
		backup := &stubProvider{name: "backup", text: "should not be used"}

		_, err := NewChain(primary, backup).Complete(context.Background(), req())
		if err == nil {
			t.Errorf("status %d: expected an error, got success", status)
		}
		if backup.calls != 0 {
			t.Errorf("status %d: backup was called; a %d must not fall through", status, status)
		}
	}
}

func TestChainTriesEveryProviderBeforeGivingUp(t *testing.T) {
	a := &stubProvider{name: "a", err: &providerError{provider: "a", status: 500}}
	b := &stubProvider{name: "b", err: &providerError{provider: "b", status: 500}}
	c := &stubProvider{name: "c", err: &providerError{provider: "c", status: 500}}

	_, err := NewChain(a, b, c).WithRetry(NoRetry()).Complete(context.Background(), req())
	if err == nil {
		t.Fatal("expected an error when every provider fails")
	}
	// The message has to name each failure, or debugging a chain is guesswork.
	for _, name := range []string{"a", "b", "c"} {
		if !strings.Contains(err.Error(), name) {
			t.Errorf("error %q does not mention provider %q", err, name)
		}
	}
	if a.calls != 1 || b.calls != 1 || c.calls != 1 {
		t.Errorf("call counts = %d/%d/%d, want 1 each", a.calls, b.calls, c.calls)
	}
}

func TestChainSkipsNilProviders(t *testing.T) {
	// An unconfigured backup slot arrives as nil; the chain must ignore it
	// rather than panic.
	chain := NewChain(nil, &stubProvider{name: "only", text: "ok"}, nil)
	if chain.Len() != 1 {
		t.Fatalf("Len = %d, want 1", chain.Len())
	}
	if _, err := chain.Complete(context.Background(), req()); err != nil {
		t.Fatalf("Complete: %v", err)
	}
}

func TestEmptyChain(t *testing.T) {
	_, err := NewChain().Complete(context.Background(), req())
	if !errors.Is(err, ErrNoProviders) {
		t.Errorf("got %v, want ErrNoProviders", err)
	}
}

func TestChainStopsWhenContextIsCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	primary := &stubProvider{name: "primary", err: &providerError{provider: "primary", status: 500}}
	backup := &stubProvider{name: "backup", text: "should not be used"}

	if _, err := NewChain(primary, backup).Complete(ctx, req()); err == nil {
		t.Fatal("expected an error for a cancelled context")
	}
	if backup.calls != 0 {
		t.Error("backup ran after the caller had already given up")
	}
}

func TestOnFallbackReportsEachFailure(t *testing.T) {
	var seen []string
	chain := NewChain(
		&stubProvider{name: "primary", err: &providerError{provider: "primary", status: 429}},
		&stubProvider{name: "backup", text: "ok"},
	).WithRetry(NoRetry()).OnFallback(func(provider string, _ error) { seen = append(seen, provider) })

	if _, err := chain.Complete(context.Background(), req()); err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if len(seen) != 1 || seen[0] != "primary" {
		t.Errorf("fallback callback saw %v, want [primary]", seen)
	}
}
