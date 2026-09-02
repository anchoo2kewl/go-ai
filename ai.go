// Package ai is a small provider abstraction for chat and vision LLM calls,
// with an ordered fallback chain.
//
// The problem it solves: an app that talks to one provider directly ends up
// with that provider's URL shape baked into every call site, and adding a
// backup means duplicating the orchestration everywhere. Here a Provider is an
// interface, a Chain is an ordered list of them, and the app makes one call.
//
// Quick start:
//
//	chain, err := ai.ChainFromEnv()   // AI_1_*, AI_2_*, AI_3_*
//	if err != nil {
//		log.Fatal(err)
//	}
//
//	resp, err := chain.Complete(ctx, ai.Request{
//		System:    "You are a nutrition assistant. Reply with JSON only.",
//		Messages:  []ai.Message{ai.UserText("Estimate the calories in this meal.")},
//		MaxTokens: 1000,
//		JSON:      true,
//	})
//	if err != nil {
//		log.Fatal(err)
//	}
//	fmt.Println(resp.Provider, resp.Model, resp.Text)
//
// Deliberately out of scope: caching, quotas and rate limiting. Those need the
// app's own schema and policy, so they belong in the app rather than here.
package ai

import (
	"context"
	"fmt"
	"net/http"
	"time"
)

// Role is who produced a message.
type Role string

// Message roles.
const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// Image is an inline image attached to a message, for vision requests such as
// estimating a meal from a photo.
type Image struct {
	// MediaType is an IANA type: image/jpeg, image/png, image/webp, image/gif.
	MediaType string
	// Data is the raw bytes. Providers are sent base64; callers pass bytes.
	Data []byte
}

// Message is one turn of a conversation.
type Message struct {
	Role   Role
	Text   string
	Images []Image
}

// UserText builds a plain text message from the user.
func UserText(text string) Message {
	return Message{Role: RoleUser, Text: text}
}

// UserImage builds a user message carrying an image and a prompt about it.
func UserImage(text, mediaType string, data []byte) Message {
	return Message{
		Role:   RoleUser,
		Text:   text,
		Images: []Image{{MediaType: mediaType, Data: data}},
	}
}

// Request is a single completion request. Model may be empty, in which case
// the provider's configured default is used.
type Request struct {
	Model       string
	System      string
	Messages    []Message
	MaxTokens   int
	Temperature float64
	// JSON asks the provider for a JSON object. Support varies, so the
	// prompt should say so too; ExtractJSON handles what comes back.
	JSON bool
}

// Usage is the token accounting a provider reported.
type Usage struct {
	InputTokens  int
	OutputTokens int
}

// Total returns the combined token count.
func (u Usage) Total() int { return u.InputTokens + u.OutputTokens }

// Response is a completed request, including which provider actually served
// it — with a fallback chain that is not knowable in advance.
type Response struct {
	Text     string
	Usage    Usage
	Model    string
	Provider string
	// Attempts is how many providers were tried, so a caller can tell a clean
	// first-choice answer from one that fell through to a backup.
	Attempts int
	// Retries is how many times the answering provider had to be retried
	// before it succeeded. Non-zero means a slot is struggling even though the
	// request ultimately worked — worth surfacing rather than hiding.
	Retries int
}

// Provider is one LLM backend.
type Provider interface {
	// Name identifies the provider in logs and in Response.Provider.
	Name() string
	// Complete performs one completion.
	Complete(ctx context.Context, req Request) (Response, error)
}

// DefaultTimeout is the per-request HTTP timeout when none is configured.
// Generous because reasoning models on a long prompt genuinely take minutes.
const DefaultTimeout = 150 * time.Second

// httpClient returns the client a provider should use.
func httpClient(timeout time.Duration) *http.Client {
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	return &http.Client{Timeout: timeout}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func clampTokens(n int) int {
	if n <= 0 {
		return 1024
	}
	return n
}

// providerError wraps a provider failure with its HTTP status so the chain can
// decide whether falling through to a backup is worth trying.
type providerError struct {
	provider string
	status   int
	message  string
	// retryAfter is the interval the provider asked us to wait, from its
	// Retry-After header. Zero when it did not say.
	retryAfter time.Duration
	// transient marks a failure that a moment's wait might survive — a dropped
	// connection or a read that died mid-body.
	//
	// It exists because a zero status means five different things: a transport
	// failure, but also "no API key configured", "request has no messages" and
	// other deterministic mistakes. Retrying those only adds latency to an
	// answer that was never coming, so only the wire-level sites set this.
	transient bool
}

func (e *providerError) Error() string {
	if e.status > 0 {
		return fmt.Sprintf("ai: %s returned %d: %s", e.provider, e.status, e.message)
	}
	return fmt.Sprintf("ai: %s: %s", e.provider, e.message)
}

// Status returns the HTTP status the provider responded with, or 0.
func (e *providerError) Status() int { return e.status }

// RetryAfter returns the interval the provider asked us to wait, or 0.
func (e *providerError) RetryAfter() time.Duration { return e.retryAfter }
