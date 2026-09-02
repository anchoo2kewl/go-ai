package ai

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"
)

// Slot is one rung of a fallback chain: the primary, then each backup.
type Slot struct {
	// Provider is "anthropic" or any OpenAI-compatible name — see
	// KnownProviders. Required.
	Provider string
	// Model is the default model id for this slot.
	Model string
	// APIKey for this provider. A local Ollama may leave it empty.
	APIKey string
	// BaseURL overrides the built-in endpoint; required for a provider not in
	// the built-in list.
	BaseURL string
	// Timeout for requests to this slot. Zero uses DefaultTimeout.
	Timeout time.Duration
}

// Configured reports whether the slot has enough to build a provider.
func (s Slot) Configured() bool {
	if strings.TrimSpace(s.Provider) == "" {
		return false
	}
	if s.APIKey != "" {
		return true
	}
	// Only a keyless local endpoint is usable without a key.
	return s.BaseURL != "" || strings.EqualFold(s.Provider, "ollama")
}

// NewProvider builds the provider a slot describes.
func NewProvider(s Slot) (Provider, error) {
	name := strings.ToLower(strings.TrimSpace(s.Provider))
	if name == "" {
		return nil, fmt.Errorf("ai: slot has no provider")
	}

	opts := []ProviderOption{WithModel(s.Model), WithTimeout(s.Timeout)}
	if s.BaseURL != "" {
		opts = append(opts, WithBaseURL(s.BaseURL))
	}

	if name == "anthropic" || name == "claude" {
		return NewAnthropic(s.APIKey, opts...), nil
	}

	// Refuse rather than guess: defaulting an unknown provider to some
	// vendor's endpoint would send this key somewhere the caller never chose.
	if s.BaseURL == "" && BaseURLFor(name) == "" {
		return nil, fmt.Errorf("ai: unknown provider %q and no base URL given (known: %s)",
			name, strings.Join(KnownProviders(), ", "))
	}
	return NewOpenAICompat(name, s.APIKey, opts...), nil
}

// NewChainFromSlots builds a chain from slots in priority order, skipping any
// that are not configured — so an app can pass three slots and get a working
// chain when only the first is filled in.
func NewChainFromSlots(slots ...Slot) (*Chain, error) {
	providers := make([]Provider, 0, len(slots))
	for i, s := range slots {
		if !s.Configured() {
			continue
		}
		p, err := NewProvider(s)
		if err != nil {
			return nil, fmt.Errorf("ai: slot %d: %w", i+1, err)
		}
		providers = append(providers, p)
	}
	if len(providers) == 0 {
		return nil, ErrNoProviders
	}
	return NewChain(providers...), nil
}

// EnvPrefix is the default prefix for slot environment variables.
const EnvPrefix = "AI"

// SlotsFromEnv reads numbered slots from the environment, starting at 1 and
// stopping at the first gap:
//
//	AI_1_PROVIDER, AI_1_MODEL, AI_1_API_KEY, AI_1_BASE_URL, AI_1_TIMEOUT_SECONDS
//	AI_2_...   (first backup)
//	AI_3_...   (second backup)
//
// Using one convention across apps means a chain is configured the same way
// everywhere, and moving a key between slots is an env change rather than a
// code change.
func SlotsFromEnv(prefix string) []Slot {
	if prefix == "" {
		prefix = EnvPrefix
	}

	var slots []Slot
	for i := 1; ; i++ {
		key := fmt.Sprintf("%s_%d_", prefix, i)
		provider := strings.TrimSpace(os.Getenv(key + "PROVIDER"))
		if provider == "" {
			break
		}

		slot := Slot{
			Provider: provider,
			Model:    strings.TrimSpace(os.Getenv(key + "MODEL")),
			APIKey:   strings.TrimSpace(os.Getenv(key + "API_KEY")),
			BaseURL:  strings.TrimSpace(os.Getenv(key + "BASE_URL")),
		}
		if raw := strings.TrimSpace(os.Getenv(key + "TIMEOUT_SECONDS")); raw != "" {
			if secs, err := strconv.Atoi(raw); err == nil && secs > 0 {
				slot.Timeout = time.Duration(secs) * time.Second
			}
		}
		slots = append(slots, slot)
	}
	return slots
}

// ChainFromEnv builds a chain from AI_1_*, AI_2_*, AI_3_* and so on.
// It returns ErrNoProviders when nothing is configured, which a caller can
// treat as "AI features are off" rather than as a startup failure.
func ChainFromEnv() (*Chain, error) {
	return ChainFromEnvPrefix(EnvPrefix)
}

// ChainFromEnvPrefix is ChainFromEnv with a custom prefix, for an app running
// more than one chain (a cheap one for classification, a strong one for
// analysis, say).
//
// Retry is tuned chain-wide rather than per slot — per-slot retry budgets are
// complexity nobody has asked for:
//
//	AI_MAX_ATTEMPTS    total tries per provider, including the first (default 3)
//	AI_RETRY_BASE_MS   first backoff interval in milliseconds (default 500)
func ChainFromEnvPrefix(prefix string) (*Chain, error) {
	chain, err := NewChainFromSlots(SlotsFromEnv(prefix)...)
	if err != nil {
		return nil, err
	}
	return chain.WithRetry(RetryFromEnv(prefix)), nil
}

// RetryFromEnv reads the retry policy for a prefix, falling back to
// DefaultRetryPolicy for anything unset or unparseable.
func RetryFromEnv(prefix string) RetryPolicy {
	if prefix == "" {
		prefix = EnvPrefix
	}
	p := DefaultRetryPolicy()

	if raw := strings.TrimSpace(os.Getenv(prefix + "_MAX_ATTEMPTS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 1 {
			p.MaxAttempts = n
		}
	}
	if raw := strings.TrimSpace(os.Getenv(prefix + "_RETRY_BASE_MS")); raw != "" {
		if ms, err := strconv.Atoi(raw); err == nil && ms > 0 {
			p.BaseDelay = time.Duration(ms) * time.Millisecond
		}
	}
	return p
}
