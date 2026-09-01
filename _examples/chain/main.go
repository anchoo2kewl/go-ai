// Command chain is a runnable go-ai example.
//
// Configure at least one slot, then run it:
//
//	export AI_1_PROVIDER=anthropic
//	export AI_1_MODEL=claude-sonnet-5
//	export AI_1_API_KEY=sk-ant-...
//	go run ./_examples/chain "Name three compound lifts."
//
// Add AI_2_* and AI_3_* to see the fallback in action — point the first slot
// at a bad key and watch it fall through to the backup.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"time"

	ai "github.com/anchoo2kewl/go-ai"
)

func main() {
	chain, err := ai.ChainFromEnv()
	if errors.Is(err, ai.ErrNoProviders) {
		log.Fatal("no providers configured; set AI_1_PROVIDER, AI_1_MODEL and AI_1_API_KEY")
	}
	if err != nil {
		log.Fatal(err)
	}

	chain.OnFallback(func(provider string, err error) {
		fmt.Fprintf(os.Stderr, "  ! %s failed, trying the next: %v\n", provider, err)
	})

	prompt := strings.Join(os.Args[1:], " ")
	if prompt == "" {
		prompt = "Name three compound lifts and say why each earns its place."
	}

	fmt.Printf("chain: %s\n\n", strings.Join(chain.Names(), " -> "))

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	resp, err := chain.Complete(ctx, ai.Request{
		System:    "You are a concise strength coach. Two sentences per point.",
		Messages:  []ai.Message{ai.UserText(prompt)},
		MaxTokens: 600,
	})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(resp.Text)
	fmt.Printf("\n--- served by %s (%s), %d in / %d out, %d attempt(s)\n",
		resp.Provider, resp.Model, resp.Usage.InputTokens, resp.Usage.OutputTokens, resp.Attempts)
}
