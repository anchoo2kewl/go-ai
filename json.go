package ai

import (
	"encoding/json"
	"errors"
	"strings"
)

// ErrNoJSON is returned when a reply contains no JSON value at all.
var ErrNoJSON = errors.New("ai: no JSON found in response")

// ExtractJSON pulls the first complete JSON object or array out of a model
// reply and unmarshals it into v.
//
// Models wrap JSON in prose and code fences however much the prompt forbids
// it, and a reply that hits the token ceiling stops mid-structure. This finds
// the value, and repairs a truncated one by closing what is still open —
// emitting only a prefix of what the model actually said, so the repair can
// drop data but never invent it.
func ExtractJSON(reply string, v any) error {
	raw, ok := findJSON(reply)
	if !ok {
		return ErrNoJSON
	}

	if err := json.Unmarshal([]byte(raw), v); err == nil {
		return nil
	}

	repaired, ok := repairTruncated(raw)
	if !ok {
		return ErrNoJSON
	}
	if err := json.Unmarshal([]byte(repaired), v); err != nil {
		return err
	}
	return nil
}

// findJSON returns the first balanced JSON object or array in s.
func findJSON(s string) (string, bool) {
	s = stripFences(s)

	start := -1
	var opener byte
	for i := 0; i < len(s); i++ {
		if s[i] == '{' || s[i] == '[' {
			start = i
			opener = s[i]
			break
		}
	}
	if start == -1 {
		return "", false
	}

	end, complete := balancedEnd(s, start, opener)
	if complete {
		return s[start : end+1], true
	}
	// Unbalanced: hand back the remainder so the repair can try to close it.
	return s[start:], true
}

// stripFences removes a leading ```json (or ```) fence and its closing pair.
func stripFences(s string) string {
	t := strings.TrimSpace(s)
	if !strings.HasPrefix(t, "```") {
		return s
	}
	if i := strings.IndexByte(t, '\n'); i != -1 {
		t = t[i+1:]
	}
	if i := strings.LastIndex(t, "```"); i != -1 {
		t = t[:i]
	}
	return t
}

// balancedEnd walks from start tracking nesting depth, and reports the index
// of the matching close plus whether one was found.
//
// It tracks string state and escapes, so a brace inside a string value — a
// food called "chicken {special}" — doesn't corrupt the depth count.
func balancedEnd(s string, start int, opener byte) (int, bool) {
	closer := byte('}')
	if opener == '[' {
		closer = ']'
	}

	depth := 0
	inString := false
	escaped := false

	for i := start; i < len(s); i++ {
		c := s[i]

		if escaped {
			escaped = false
			continue
		}
		if c == '\\' && inString {
			escaped = true
			continue
		}
		if c == '"' {
			inString = !inString
			continue
		}
		if inString {
			continue
		}

		switch c {
		case opener:
			depth++
		case closer:
			depth--
			if depth == 0 {
				return i, true
			}
		}
	}
	return len(s) - 1, false
}

// cutPoint is a position where the value could be truncated cleanly, together
// with the containers still open there.
type cutPoint struct {
	index int
	stack string
}

// repairTruncated closes a JSON value that was cut off mid-generation.
//
// It works by collecting every position where a value ended cleanly — a closed
// container, a closed string, a completed literal — then walking those
// backwards, closing the containers still open at each and keeping the first
// result that actually parses.
//
// The output is therefore always a prefix of the input plus closing
// punctuation. A partial trailing item is dropped rather than guessed at, so a
// repair can lose what the model said but can never invent anything it didn't.
// A number is only ever a cut point when a delimiter follows it, which is what
// stops a truncated 1234 from being salvaged as 12.
func repairTruncated(s string) (string, bool) {
	var (
		cuts    []cutPoint
		stack   []byte
		inStr   bool
		escaped bool
	)

	for i := 0; i < len(s); i++ {
		c := s[i]

		if escaped {
			escaped = false
			continue
		}
		if c == '\\' && inStr {
			escaped = true
			continue
		}
		if c == '"' {
			inStr = !inStr
			if !inStr {
				// A closed string: a complete value, or a complete key. Which
				// one it is doesn't matter — an unusable cut simply fails to
				// parse and the search moves on.
				cuts = append(cuts, cutPoint{i, string(stack)})
			}
			continue
		}
		if inStr {
			continue
		}

		switch c {
		case '{', '[':
			stack = append(stack, c)
		case '}', ']':
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
			cuts = append(cuts, cutPoint{i, string(stack)})
		default:
			// A literal is only complete once something delimits it. Without
			// that, the input ended mid-token and the bytes so far are not a
			// value.
			if isLiteralByte(c) && i+1 < len(s) && isDelimiter(s[i+1]) {
				cuts = append(cuts, cutPoint{i, string(stack)})
			}
		}
	}

	if len(stack) == 0 && json.Valid([]byte(s)) {
		return s, true
	}

	for k := len(cuts) - 1; k >= 0; k-- {
		cut := cuts[k]
		prefix := strings.TrimRight(s[:cut.index+1], " \t\n\r,")

		var b strings.Builder
		b.WriteString(prefix)
		for i := len(cut.stack) - 1; i >= 0; i-- {
			if cut.stack[i] == '{' {
				b.WriteByte('}')
			} else {
				b.WriteByte(']')
			}
		}

		if out := b.String(); json.Valid([]byte(out)) {
			return out, true
		}
	}

	return "", false
}

func isLiteralByte(c byte) bool {
	switch {
	case c >= '0' && c <= '9':
		return true
	// The last byte of true, false and null respectively.
	case c == 'e' || c == 'l':
		return true
	}
	return false
}

func isDelimiter(c byte) bool {
	switch c {
	case ',', '}', ']', ' ', '\t', '\n', '\r':
		return true
	}
	return false
}
