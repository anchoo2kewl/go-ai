package ai

import "time"

// ProviderOption configures a provider at construction.
type ProviderOption func(*providerConfig)

type providerConfig struct {
	baseURL string
	model   string
	timeout time.Duration
}

func applyProviderOptions(opts []ProviderOption) providerConfig {
	var cfg providerConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	return cfg
}

// WithBaseURL overrides the endpoint. Required for an OpenAI-compatible
// provider that isn't in the built-in list, and useful for pointing at a
// proxy or a local model server.
func WithBaseURL(url string) ProviderOption {
	return func(c *providerConfig) { c.baseURL = url }
}

// WithModel sets the default model for requests that don't name one.
func WithModel(model string) ProviderOption {
	return func(c *providerConfig) { c.model = model }
}

// WithTimeout sets the per-request HTTP timeout. Defaults to DefaultTimeout.
func WithTimeout(d time.Duration) ProviderOption {
	return func(c *providerConfig) { c.timeout = d }
}
