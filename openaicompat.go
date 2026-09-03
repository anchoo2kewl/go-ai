package ai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

// Known base URLs for the OpenAI-compatible /chat/completions shape.
//
// This one client covers every provider in this map plus anything else that
// speaks the same protocol — which is most of them. Pass WithBaseURL for a
// provider not listed here.
var openAICompatBaseURLs = map[string]string{
	"openai":     "https://api.openai.com/v1",
	"nvidia":     "https://integrate.api.nvidia.com/v1",
	"deepseek":   "https://api.deepseek.com/v1",
	"openrouter": "https://openrouter.ai/api/v1",
	"groq":       "https://api.groq.com/openai/v1",
	"together":   "https://api.together.xyz/v1",
	"mistral":    "https://api.mistral.ai/v1",
	"ollama":     "http://localhost:11434/v1",
	"xai":        "https://api.x.ai/v1",
}

// BaseURLFor returns the known endpoint for a provider name, or "" when the
// name is unknown.
//
// Returning empty rather than a default is deliberate: silently falling back
// to some other vendor's endpoint sends the caller's API key to a service they
// did not choose.
func BaseURLFor(provider string) string {
	return openAICompatBaseURLs[strings.ToLower(strings.TrimSpace(provider))]
}

// KnownProviders lists the provider names with a built-in endpoint.
func KnownProviders() []string {
	out := make([]string, 0, len(openAICompatBaseURLs)+1)
	out = append(out, "anthropic")
	for name := range openAICompatBaseURLs {
		out = append(out, name)
	}
	return out
}

// OpenAICompat talks to any endpoint implementing OpenAI's
// POST /chat/completions.
type OpenAICompat struct {
	name    string
	apiKey  string
	baseURL string
	model   string
	client  *http.Client
}

// NewOpenAICompat builds a provider for an OpenAI-compatible endpoint.
//
// name is used for logging and for resolving a built-in base URL; pass
// WithBaseURL for anything not in the built-in list.
func NewOpenAICompat(name, apiKey string, opts ...ProviderOption) *OpenAICompat {
	cfg := applyProviderOptions(opts)
	base := firstNonEmpty(cfg.baseURL, BaseURLFor(name))
	return &OpenAICompat{
		name:    strings.ToLower(strings.TrimSpace(name)),
		apiKey:  apiKey,
		baseURL: strings.TrimRight(base, "/"),
		model:   cfg.model,
		client:  httpClient(cfg.timeout),
	}
}

// Name identifies the provider.
func (o *OpenAICompat) Name() string {
	if o.name == "" {
		return "openai-compatible"
	}
	return o.name
}

// Configured reports whether the provider can be called. A local Ollama needs
// no key, so an endpoint alone is enough.
func (o *OpenAICompat) Configured() bool {
	return o != nil && o.baseURL != "" && (o.apiKey != "" || o.name == "ollama")
}

type oaContentPart struct {
	Type     string `json:"type"`
	Text     string `json:"text,omitempty"`
	ImageURL *struct {
		URL string `json:"url"`
	} `json:"image_url,omitempty"`
}

type oaMessage struct {
	Role string `json:"role"`
	// Either a plain string or a list of content parts, depending on whether
	// the message carries images.
	Content any `json:"content"`
}

type oaRequest struct {
	Model          string      `json:"model"`
	Messages       []oaMessage `json:"messages"`
	MaxTokens      int         `json:"max_tokens,omitempty"`
	Temperature    *float64    `json:"temperature,omitempty"`
	ResponseFormat *struct {
		Type string `json:"type"`
	} `json:"response_format,omitempty"`
}

type oaResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
			// ReasoningContent is where a reasoning model puts its working.
			// Several vendors return the answer only in Content and the
			// thinking here, but when the budget runs out mid-thought Content
			// arrives empty and everything the model produced is in here.
			ReasoningContent string `json:"reasoning_content"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Model string `json:"model"`
	Usage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// Complete performs one completion.
func (o *OpenAICompat) Complete(ctx context.Context, req Request) (Response, error) {
	if o.baseURL == "" {
		return Response{}, &providerError{
			provider: o.Name(),
			message:  "no base URL: pass WithBaseURL for an unrecognised provider",
		}
	}
	if !o.Configured() {
		return Response{}, &providerError{provider: o.Name(), message: "no API key configured"}
	}

	model := firstNonEmpty(req.Model, o.model)
	if model == "" {
		return Response{}, &providerError{provider: o.Name(), message: "no model configured"}
	}

	messages := make([]oaMessage, 0, len(req.Messages)+1)
	// Unlike Anthropic, the system prompt is just the first message here.
	if req.System != "" {
		messages = append(messages, oaMessage{Role: "system", Content: req.System})
	}

	for _, m := range req.Messages {
		role := string(m.Role)
		if role == "" {
			role = string(RoleUser)
		}

		if len(m.Images) == 0 {
			messages = append(messages, oaMessage{Role: role, Content: m.Text})
			continue
		}

		parts := make([]oaContentPart, 0, len(m.Images)+1)
		if m.Text != "" {
			parts = append(parts, oaContentPart{Type: "text", Text: m.Text})
		}
		for _, img := range m.Images {
			part := oaContentPart{Type: "image_url"}
			part.ImageURL = &struct {
				URL string `json:"url"`
			}{
				// Inline data URI, so no image ever has to be publicly hosted
				// to be analysed.
				URL: "data:" + img.MediaType + ";base64," + base64.StdEncoding.EncodeToString(img.Data),
			}
			parts = append(parts, part)
		}
		messages = append(messages, oaMessage{Role: role, Content: parts})
	}

	if len(messages) == 0 {
		return Response{}, &providerError{provider: o.Name(), message: "request has no messages"}
	}

	body := oaRequest{
		Model:     model,
		Messages:  messages,
		MaxTokens: clampTokens(req.MaxTokens),
	}
	if req.Temperature > 0 {
		body.Temperature = &req.Temperature
	}
	if req.JSON {
		body.ResponseFormat = &struct {
			Type string `json:"type"`
		}{Type: "json_object"}
	}

	payload, err := json.Marshal(body)
	if err != nil {
		return Response{}, &providerError{provider: o.Name(), message: err.Error()}
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, o.baseURL+"/chat/completions", bytes.NewReader(payload))
	if err != nil {
		return Response{}, &providerError{provider: o.Name(), message: err.Error()}
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if o.apiKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+o.apiKey)
	}

	resp, err := o.client.Do(httpReq)
	if err != nil {
		// A transport failure: refused, reset, timed out. Worth another go.
		return Response{}, &providerError{provider: o.Name(), message: err.Error(), transient: true}
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return Response{}, &providerError{provider: o.Name(), message: err.Error(), transient: true}
	}

	if resp.StatusCode != http.StatusOK {
		return Response{}, &providerError{
			provider:   o.Name(),
			status:     resp.StatusCode,
			message:    truncate(extractAPIError(raw), 300),
			retryAfter: parseRetryAfter(resp.Header.Get("Retry-After")),
		}
	}

	var parsed oaResponse
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return Response{}, &providerError{provider: o.Name(), message: "could not decode response: " + err.Error()}
	}
	if parsed.Error != nil {
		return Response{}, &providerError{provider: o.Name(), message: truncate(parsed.Error.Message, 300)}
	}
	if len(parsed.Choices) == 0 {
		return Response{}, &providerError{provider: o.Name(), message: "response contained no choices"}
	}

	choice := parsed.Choices[0]
	text := choice.Message.Content

	// A reasoning model spends part of its budget thinking, and that thinking
	// comes out of the same allowance as the answer. Run out mid-thought and
	// the answer field arrives empty with finish_reason "length", while
	// everything the model actually produced sits in the reasoning field.
	//
	// Salvaging it is worthwhile because these models often reason *in* the
	// requested format — a JSON object the caller asked for is frequently
	// there in full. ExtractJSON is defensive enough to find it or to fail
	// cleanly, which beats discarding a paid-for response outright.
	if strings.TrimSpace(text) == "" && strings.TrimSpace(choice.Message.ReasoningContent) != "" {
		text = choice.Message.ReasoningContent
	}

	if strings.TrimSpace(text) == "" {
		// Nothing usable anywhere. Saying which finish reason caused it is
		// what turns "the AI failed" into "the token budget was too small".
		return Response{}, &providerError{
			provider: o.Name(),
			message:  "empty completion (finish_reason: " + choice.FinishReason + ")",
		}
	}

	return Response{
		Text:     text,
		Model:    firstNonEmpty(parsed.Model, model),
		Provider: o.Name(),
		Usage: Usage{
			InputTokens:  parsed.Usage.PromptTokens,
			OutputTokens: parsed.Usage.CompletionTokens,
		},
	}, nil
}
