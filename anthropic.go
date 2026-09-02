package ai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Anthropic default endpoint, version header and model.
const (
	AnthropicBaseURL      = "https://api.anthropic.com/v1"
	AnthropicVersion      = "2023-06-01"
	AnthropicDefaultModel = "claude-sonnet-5"
)

// Anthropic talks to the Claude Messages API.
//
// It is a separate implementation rather than a base URL on the
// OpenAI-compatible client because the Messages API differs where it matters:
// the system prompt is a top-level field, not a message, and image blocks use
// a different shape. Routing Claude through an OpenAI-shaped client is what
// silently breaks vision.
type Anthropic struct {
	apiKey  string
	baseURL string
	model   string
	client  *http.Client
}

// NewAnthropic builds a Claude provider. Model may be empty for the default.
func NewAnthropic(apiKey string, opts ...ProviderOption) *Anthropic {
	cfg := applyProviderOptions(opts)
	return &Anthropic{
		apiKey:  apiKey,
		baseURL: strings.TrimRight(firstNonEmpty(cfg.baseURL, AnthropicBaseURL), "/"),
		model:   firstNonEmpty(cfg.model, AnthropicDefaultModel),
		client:  httpClient(cfg.timeout),
	}
}

// Name identifies the provider.
func (a *Anthropic) Name() string { return "anthropic" }

// Configured reports whether an API key is present.
func (a *Anthropic) Configured() bool { return a != nil && a.apiKey != "" }

type anthropicContent struct {
	Type   string             `json:"type"`
	Text   string             `json:"text,omitempty"`
	Source *anthropicImageSrc `json:"source,omitempty"`
}

type anthropicImageSrc struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type anthropicMessage struct {
	Role    string             `json:"role"`
	Content []anthropicContent `json:"content"`
}

type anthropicRequest struct {
	Model       string             `json:"model"`
	System      string             `json:"system,omitempty"`
	Messages    []anthropicMessage `json:"messages"`
	MaxTokens   int                `json:"max_tokens"`
	Temperature *float64           `json:"temperature,omitempty"`
}

type anthropicResponse struct {
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	Model string `json:"model"`
	Usage struct {
		InputTokens  int `json:"input_tokens"`
		OutputTokens int `json:"output_tokens"`
	} `json:"usage"`
	Error *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

// Complete performs one completion against the Messages API.
func (a *Anthropic) Complete(ctx context.Context, req Request) (Response, error) {
	if !a.Configured() {
		return Response{}, &providerError{provider: a.Name(), message: "no API key configured"}
	}

	model := firstNonEmpty(req.Model, a.model)

	messages := make([]anthropicMessage, 0, len(req.Messages))
	for _, m := range req.Messages {
		content := make([]anthropicContent, 0, len(m.Images)+1)
		// Images before text: Claude attends better when the question follows
		// what it is being asked about.
		for _, img := range m.Images {
			content = append(content, anthropicContent{
				Type: "image",
				Source: &anthropicImageSrc{
					Type:      "base64",
					MediaType: img.MediaType,
					Data:      base64.StdEncoding.EncodeToString(img.Data),
				},
			})
		}
		if m.Text != "" {
			content = append(content, anthropicContent{Type: "text", Text: m.Text})
		}
		if len(content) == 0 {
			continue
		}

		role := string(m.Role)
		if role == "" {
			role = string(RoleUser)
		}
		messages = append(messages, anthropicMessage{Role: role, Content: content})
	}
	if len(messages) == 0 {
		return Response{}, &providerError{provider: a.Name(), message: "request has no messages"}
	}

	body := anthropicRequest{
		Model:     model,
		System:    req.System,
		Messages:  messages,
		MaxTokens: clampTokens(req.MaxTokens),
	}
	if req.Temperature > 0 {
		body.Temperature = &req.Temperature
	}

	payload, err := json.Marshal(body)
	if err != nil {
		return Response{}, &providerError{provider: a.Name(), message: err.Error()}
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, a.baseURL+"/messages", bytes.NewReader(payload))
	if err != nil {
		return Response{}, &providerError{provider: a.Name(), message: err.Error()}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("x-api-key", a.apiKey)
	httpReq.Header.Set("anthropic-version", AnthropicVersion)

	resp, err := a.client.Do(httpReq)
	if err != nil {
		// A transport failure: refused, reset, timed out. Worth another go.
		return Response{}, &providerError{provider: a.Name(), message: err.Error(), transient: true}
	}
	defer resp.Body.Close()

	// Cap the read: a broken gateway can otherwise stream HTML forever.
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return Response{}, &providerError{provider: a.Name(), message: err.Error(), transient: true}
	}

	if resp.StatusCode != http.StatusOK {
		return Response{}, &providerError{
			provider:   a.Name(),
			status:     resp.StatusCode,
			message:    truncate(extractAPIError(raw), 300),
			retryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
		}
	}

	var parsed anthropicResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return Response{}, &providerError{provider: a.Name(), message: "could not decode response: " + err.Error()}
	}
	if parsed.Error != nil {
		return Response{}, &providerError{provider: a.Name(), message: truncate(parsed.Error.Message, 300)}
	}

	var text strings.Builder
	for _, block := range parsed.Content {
		if block.Type == "text" {
			text.WriteString(block.Text)
		}
	}
	if text.Len() == 0 {
		return Response{}, &providerError{provider: a.Name(), message: "response contained no text"}
	}

	return Response{
		Text:     text.String(),
		Model:    firstNonEmpty(parsed.Model, model),
		Provider: a.Name(),
		Usage: Usage{
			InputTokens:  parsed.Usage.InputTokens,
			OutputTokens: parsed.Usage.OutputTokens,
		},
	}, nil
}

// extractAPIError pulls a human message out of an error body, falling back to
// the raw text when it isn't the shape we expect.
func extractAPIError(raw []byte) string {
	var envelope struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
		} `json:"error"`
		Message string `json:"message"`
		Detail  string `json:"detail"`
	}
	if err := json.Unmarshal(raw, &envelope); err == nil {
		if m := firstNonEmpty(envelope.Error.Message, envelope.Message, envelope.Detail, envelope.Error.Type); m != "" {
			return m
		}
	}
	return strings.TrimSpace(string(raw))
}

// parseRetryAfter reads a Retry-After header, which providers send either as
// a number of seconds or as an HTTP date. Returns 0 when absent or unparseable
// — an unreadable hint is no worse than no hint.
func parseRetryAfter(v string) time.Duration {
	v = strings.TrimSpace(v)
	if v == "" {
		return 0
	}
	if secs, err := strconv.Atoi(v); err == nil {
		if secs <= 0 {
			return 0
		}
		return time.Duration(secs) * time.Second
	}
	if t, err := http.ParseTime(v); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}

func truncate(s string, n int) string {
	s = strings.TrimSpace(s)
	if len(s) <= n {
		return s
	}
	return s[:n] + "…"
}
