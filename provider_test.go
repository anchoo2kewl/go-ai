package ai

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// These exercise the real HTTP clients against a stub server, so the request
// each provider actually puts on the wire is checked rather than assumed.

func TestAnthropicRequestShape(t *testing.T) {
	var got struct {
		Model    string `json:"model"`
		System   string `json:"system"`
		Messages []struct {
			Role    string `json:"role"`
			Content []struct {
				Type   string `json:"type"`
				Text   string `json:"text"`
				Source *struct {
					Type      string `json:"type"`
					MediaType string `json:"media_type"`
					Data      string `json:"data"`
				} `json:"source"`
			} `json:"content"`
		} `json:"messages"`
		MaxTokens int `json:"max_tokens"`
	}

	var headers http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		headers = r.Header.Clone()
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("decode request: %v", err)
		}
		if r.URL.Path != "/messages" {
			t.Errorf("path = %q, want /messages", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"content":[{"type":"text","text":"chicken and rice"}],
			"model":"claude-sonnet-5","usage":{"input_tokens":12,"output_tokens":7}}`))
	}))
	defer srv.Close()

	p := NewAnthropic("test-key", WithBaseURL(srv.URL), WithModel("claude-sonnet-5"))
	resp, err := p.Complete(context.Background(), Request{
		System:    "You estimate meals.",
		Messages:  []Message{UserImage("What is this?", "image/jpeg", []byte{0xFF, 0xD8, 0xFF})},
		MaxTokens: 500,
	})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}

	if resp.Text != "chicken and rice" {
		t.Errorf("text = %q", resp.Text)
	}
	if resp.Usage.InputTokens != 12 || resp.Usage.OutputTokens != 7 {
		t.Errorf("usage = %+v", resp.Usage)
	}
	if resp.Provider != "anthropic" {
		t.Errorf("provider = %q", resp.Provider)
	}

	// Auth uses x-api-key plus a version header, not a bearer token.
	if headers.Get("x-api-key") != "test-key" {
		t.Errorf("x-api-key = %q", headers.Get("x-api-key"))
	}
	if headers.Get("anthropic-version") == "" {
		t.Error("anthropic-version header is missing")
	}

	// The system prompt is a top-level field here, never a message.
	if got.System != "You estimate meals." {
		t.Errorf("system = %q, want it sent as a top-level field", got.System)
	}
	for _, m := range got.Messages {
		if m.Role == "system" {
			t.Error("system was sent as a message; Anthropic takes it as a field")
		}
	}

	if len(got.Messages) != 1 || len(got.Messages[0].Content) != 2 {
		t.Fatalf("expected one message with an image and a text block, got %+v", got.Messages)
	}
	img := got.Messages[0].Content[0]
	if img.Type != "image" || img.Source == nil {
		t.Fatalf("first content block should be the image, got %+v", img)
	}
	if img.Source.MediaType != "image/jpeg" || img.Source.Type != "base64" {
		t.Errorf("image source = %+v", img.Source)
	}
	if img.Source.Data != "/9j/" {
		t.Errorf("image data = %q, want the base64 of the given bytes", img.Source.Data)
	}
}

func TestOpenAICompatRequestShape(t *testing.T) {
	var got struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
		MaxTokens      int `json:"max_tokens"`
		ResponseFormat *struct {
			Type string `json:"type"`
		} `json:"response_format"`
	}

	var auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		auth = r.Header.Get("Authorization")
		if r.URL.Path != "/chat/completions" {
			t.Errorf("path = %q, want /chat/completions", r.URL.Path)
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"{\"kcal\":620}"},"finish_reason":"stop"}],
			"model":"gpt-5.2","usage":{"prompt_tokens":30,"completion_tokens":9}}`))
	}))
	defer srv.Close()

	p := NewOpenAICompat("openai", "sk-test", WithBaseURL(srv.URL), WithModel("gpt-5.2"))
	resp, err := p.Complete(context.Background(), Request{
		System:    "Reply with JSON.",
		Messages:  []Message{UserText("How many calories?")},
		MaxTokens: 400,
		JSON:      true,
	})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}

	if auth != "Bearer sk-test" {
		t.Errorf("Authorization = %q", auth)
	}
	// Here the system prompt IS a message — the opposite of Anthropic.
	if len(got.Messages) != 2 || got.Messages[0].Role != "system" {
		t.Fatalf("expected the system prompt as the first message, got %+v", got.Messages)
	}
	if got.ResponseFormat == nil || got.ResponseFormat.Type != "json_object" {
		t.Error("JSON: true should set response_format")
	}

	var out struct {
		Kcal float64 `json:"kcal"`
	}
	if err := ExtractJSON(resp.Text, &out); err != nil || out.Kcal != 620 {
		t.Errorf("ExtractJSON gave %v, %v", out, err)
	}
}

func TestOpenAICompatSendsImagesAsDataURI(t *testing.T) {
	var got struct {
		Messages []struct {
			Content []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				ImageURL *struct {
					URL string `json:"url"`
				} `json:"image_url"`
			} `json:"content"`
		} `json:"messages"`
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
	}))
	defer srv.Close()

	p := NewOpenAICompat("openai", "sk-test", WithBaseURL(srv.URL), WithModel("gpt-5.2"))
	if _, err := p.Complete(context.Background(), Request{
		Messages:  []Message{UserImage("What is this?", "image/jpeg", []byte{0xFF, 0xD8, 0xFF})},
		MaxTokens: 100,
	}); err != nil {
		t.Fatalf("Complete: %v", err)
	}

	if len(got.Messages) != 1 {
		t.Fatalf("got %d messages", len(got.Messages))
	}
	var found bool
	for _, part := range got.Messages[0].Content {
		if part.Type == "image_url" && part.ImageURL != nil {
			found = true
			// Inlined, so the image never has to be publicly reachable.
			if !strings.HasPrefix(part.ImageURL.URL, "data:image/jpeg;base64,") {
				t.Errorf("image url = %q, want an inline data URI", part.ImageURL.URL)
			}
		}
	}
	if !found {
		t.Error("no image_url part was sent")
	}
}

func TestChainFallsOverBetweenRealClients(t *testing.T) {
	// The primary is rate limited; the backup answers. This is the whole point
	// of the package, exercised over real HTTP rather than stubs.
	primaryCalls, backupCalls := 0, 0

	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		primaryCalls++
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"message":"rate limit exceeded"}}`))
	}))
	defer primary.Close()

	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		backupCalls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"from the backup"}}],"model":"backup-model"}`))
	}))
	defer backup.Close()

	chain, err := NewChainFromSlots(
		Slot{Provider: "anthropic", Model: "claude-sonnet-5", APIKey: "k", BaseURL: primary.URL},
		Slot{Provider: "openai", Model: "gpt-5.2", APIKey: "k", BaseURL: backup.URL},
	)
	if err != nil {
		t.Fatalf("NewChainFromSlots: %v", err)
	}

	// NoRetry keeps this about crossing from one real client to the next; the
	// retry loop over a single client is covered in retry_test.go.
	resp, err := chain.WithRetry(NoRetry()).Complete(context.Background(), Request{
		Messages:  []Message{UserText("hello")},
		MaxTokens: 100,
	})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Text != "from the backup" {
		t.Errorf("text = %q, want the backup's answer", resp.Text)
	}
	if resp.Provider != "openai" || resp.Attempts != 2 {
		t.Errorf("provider = %q after %d attempts, want openai after 2", resp.Provider, resp.Attempts)
	}
	if primaryCalls != 1 || backupCalls != 1 {
		t.Errorf("calls: primary %d, backup %d; want 1 each", primaryCalls, backupCalls)
	}
}

func TestChainStopsAtBadRequestAcrossRealClients(t *testing.T) {
	backupCalls := 0

	primary := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"max_tokens exceeds the model limit"}}`))
	}))
	defer primary.Close()

	backup := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		backupCalls++
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"should not happen"}}]}`))
	}))
	defer backup.Close()

	chain, _ := NewChainFromSlots(
		Slot{Provider: "openai", Model: "m", APIKey: "k", BaseURL: primary.URL},
		Slot{Provider: "deepseek", Model: "m", APIKey: "k", BaseURL: backup.URL},
	)

	_, err := chain.Complete(context.Background(), Request{
		Messages: []Message{UserText("hello")}, MaxTokens: 100,
	})
	if err == nil {
		t.Fatal("expected the 400 to be returned, not retried")
	}
	if backupCalls != 0 {
		t.Error("the backup was called for a request the primary rejected on its merits")
	}
	// The message has to carry the provider's own explanation.
	if !strings.Contains(err.Error(), "max_tokens") {
		t.Errorf("error %q loses the provider's explanation", err)
	}
}

func TestUnknownProviderIsRejected(t *testing.T) {
	// Never silently default an unknown name to some other vendor's endpoint —
	// that would post the caller's key somewhere they never chose.
	_, err := NewProvider(Slot{Provider: "some-new-vendor", Model: "m", APIKey: "k"})
	if err == nil {
		t.Fatal("expected an error for an unknown provider with no base URL")
	}
	if !strings.Contains(err.Error(), "some-new-vendor") {
		t.Errorf("error %q should name the provider", err)
	}

	// With an explicit base URL it is fine.
	if _, err := NewProvider(Slot{
		Provider: "some-new-vendor", Model: "m", APIKey: "k", BaseURL: "https://example.test/v1",
	}); err != nil {
		t.Errorf("an explicit base URL should be accepted: %v", err)
	}
}

func TestSlotConfigured(t *testing.T) {
	cases := []struct {
		name string
		slot Slot
		want bool
	}{
		{"complete", Slot{Provider: "openai", APIKey: "k"}, true},
		{"no provider", Slot{APIKey: "k"}, false},
		{"no key", Slot{Provider: "openai"}, false},
		{"ollama needs no key", Slot{Provider: "ollama"}, true},
		{"custom endpoint without a key", Slot{Provider: "local", BaseURL: "http://x/v1"}, true},
	}
	for _, tc := range cases {
		if got := tc.slot.Configured(); got != tc.want {
			t.Errorf("%s: Configured() = %v, want %v", tc.name, got, tc.want)
		}
	}
}

func TestSlotsFromEnvStopsAtTheFirstGap(t *testing.T) {
	t.Setenv("TESTAI_1_PROVIDER", "anthropic")
	t.Setenv("TESTAI_1_MODEL", "claude-sonnet-5")
	t.Setenv("TESTAI_1_API_KEY", "k1")
	t.Setenv("TESTAI_2_PROVIDER", "openai")
	t.Setenv("TESTAI_2_MODEL", "gpt-5.2")
	t.Setenv("TESTAI_2_API_KEY", "k2")
	// No TESTAI_3_PROVIDER, but a stray slot 4 that must not be picked up.
	t.Setenv("TESTAI_4_PROVIDER", "groq")

	slots := SlotsFromEnv("TESTAI")
	if len(slots) != 2 {
		t.Fatalf("got %d slots, want 2 (the scan stops at the first gap)", len(slots))
	}
	if slots[0].Provider != "anthropic" || slots[1].Provider != "openai" {
		t.Errorf("slots = %+v", slots)
	}
	if slots[0].APIKey != "k1" {
		t.Errorf("slot 1 key = %q", slots[0].APIKey)
	}

	chain, err := NewChainFromSlots(slots...)
	if err != nil {
		t.Fatalf("NewChainFromSlots: %v", err)
	}
	if names := chain.Names(); len(names) != 2 || names[0] != "anthropic" {
		t.Errorf("chain names = %v", names)
	}
}

// A reasoning model spends part of its token budget thinking, and that
// thinking comes out of the same allowance as the answer. When the budget runs
// out mid-thought the answer field is empty and everything the model produced
// is in the reasoning field — which is where a requested JSON object often
// sits, complete.
//
// This is a real production failure: a food photo returned
// "empty completion (finish_reason: length)" on every attempt, so every
// request fell through to a backup provider that was itself unresponsive.
func TestReasoningContentIsSalvagedWhenTheAnswerIsEmpty(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"",
			"reasoning_content":"Looking at the plate: {\"kcal\": 540}"},
			"finish_reason":"length"}],"model":"reasoner"}`))
	}))
	defer srv.Close()

	p := NewOpenAICompat("deepseek", "k", WithBaseURL(srv.URL), WithModel("reasoner"))
	resp, err := p.Complete(context.Background(), Request{
		Messages:  []Message{UserText("how many calories?")},
		MaxTokens: 100,
	})
	if err != nil {
		t.Fatalf("a recoverable response was discarded: %v", err)
	}

	var out struct {
		Kcal float64 `json:"kcal"`
	}
	if err := ExtractJSON(resp.Text, &out); err != nil || out.Kcal != 540 {
		t.Errorf("could not read the salvaged answer: %v, %+v", err, out)
	}
}

func TestEmptyEverywhereStillReportsTheFinishReason(t *testing.T) {
	// With nothing in either field there is nothing to salvage, and the
	// finish reason is what turns "the AI failed" into "the budget was too
	// small" — so it has to survive into the error.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"","reasoning_content":"  "},
			"finish_reason":"length"}]}`))
	}))
	defer srv.Close()

	p := NewOpenAICompat("deepseek", "k", WithBaseURL(srv.URL), WithModel("m"))
	_, err := p.Complete(context.Background(), Request{
		Messages: []Message{UserText("hi")}, MaxTokens: 10,
	})
	if err == nil {
		t.Fatal("an entirely empty completion was accepted")
	}
	if !strings.Contains(err.Error(), "length") {
		t.Errorf("error %q does not name the finish reason", err)
	}
}

// The ordinary case must not regress: a model that answers normally is used
// as-is, and its reasoning is ignored.
func TestContentWinsOverReasoning(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"the real answer",
			"reasoning_content":"some thinking"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	p := NewOpenAICompat("deepseek", "k", WithBaseURL(srv.URL), WithModel("m"))
	resp, err := p.Complete(context.Background(), Request{
		Messages: []Message{UserText("hi")}, MaxTokens: 10,
	})
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if resp.Text != "the real answer" {
		t.Errorf("text = %q, want the content field", resp.Text)
	}
}
