package ai

import (
	"errors"
	"testing"
)

type meal struct {
	Name  string     `json:"name"`
	Kcal  float64    `json:"kcal"`
	Items []mealItem `json:"items"`
}

type mealItem struct {
	Name string  `json:"name"`
	Kcal float64 `json:"kcal"`
}

func TestExtractJSONFromCleanReply(t *testing.T) {
	var m meal
	if err := ExtractJSON(`{"name":"Lunch","kcal":620}`, &m); err != nil {
		t.Fatalf("ExtractJSON: %v", err)
	}
	if m.Name != "Lunch" || m.Kcal != 620 {
		t.Errorf("got %+v, want Lunch/620", m)
	}
}

func TestExtractJSONThroughProseAndFences(t *testing.T) {
	replies := []string{
		"Here is my estimate:\n\n{\"name\":\"Lunch\",\"kcal\":620}\n\nHope that helps!",
		"```json\n{\"name\":\"Lunch\",\"kcal\":620}\n```",
		"```\n{\"name\":\"Lunch\",\"kcal\":620}\n```",
		"Sure thing! {\"name\":\"Lunch\",\"kcal\":620}",
	}
	for _, reply := range replies {
		var m meal
		if err := ExtractJSON(reply, &m); err != nil {
			t.Errorf("ExtractJSON(%q): %v", reply, err)
			continue
		}
		if m.Name != "Lunch" || m.Kcal != 620 {
			t.Errorf("ExtractJSON(%q) gave %+v", reply, m)
		}
	}
}

func TestExtractJSONIgnoresBracesInsideStrings(t *testing.T) {
	// A brace in a value must not throw off the depth count.
	var m meal
	reply := `{"name":"chicken {special} \"house\" style","kcal":700}`
	if err := ExtractJSON(reply, &m); err != nil {
		t.Fatalf("ExtractJSON: %v", err)
	}
	if m.Name != `chicken {special} "house" style` {
		t.Errorf("name = %q, escaping or brace tracking is wrong", m.Name)
	}
	if m.Kcal != 700 {
		t.Errorf("kcal = %v, want 700", m.Kcal)
	}
}

func TestExtractJSONRepairsTruncatedOutput(t *testing.T) {
	// The model hit its token ceiling partway through the third item. The
	// repair should keep the complete items and drop the partial one, rather
	// than failing outright or inventing a value.
	reply := `{"name":"Dinner","kcal":900,"items":[{"name":"Steak","kcal":600},{"name":"Potato","kcal":200},{"name":"Sal`

	var m meal
	if err := ExtractJSON(reply, &m); err != nil {
		t.Fatalf("ExtractJSON on truncated output: %v", err)
	}
	if m.Name != "Dinner" {
		t.Errorf("name = %q, want Dinner", m.Name)
	}
	if len(m.Items) != 2 {
		t.Fatalf("got %d items, want the 2 complete ones", len(m.Items))
	}
	if m.Items[0].Name != "Steak" || m.Items[1].Name != "Potato" {
		t.Errorf("items = %+v, want Steak and Potato", m.Items)
	}
}

func TestRepairNeverInventsContent(t *testing.T) {
	// Whatever the repair emits must be a prefix of the input plus closing
	// punctuation — it may lose data, but it must never add any.
	reply := `{"items":[{"name":"Rice","kcal":`
	var m meal
	if err := ExtractJSON(reply, &m); err != nil {
		t.Fatalf("ExtractJSON: %v", err)
	}
	for _, item := range m.Items {
		if item.Name == "Rice" && item.Kcal != 0 {
			t.Errorf("repair invented a calorie figure: %v", item.Kcal)
		}
	}
}

func TestExtractJSONArray(t *testing.T) {
	var items []mealItem
	if err := ExtractJSON(`Here you go: [{"name":"Rice","kcal":200},{"name":"Beans","kcal":150}]`, &items); err != nil {
		t.Fatalf("ExtractJSON: %v", err)
	}
	if len(items) != 2 || items[1].Name != "Beans" {
		t.Errorf("got %+v", items)
	}
}

func TestExtractJSONWithNoJSON(t *testing.T) {
	var m meal
	err := ExtractJSON("I'm sorry, I can't help with that.", &m)
	if !errors.Is(err, ErrNoJSON) {
		t.Errorf("got %v, want ErrNoJSON", err)
	}
}

func TestExtractJSONNestedObjects(t *testing.T) {
	var out struct {
		Plan struct {
			Week int `json:"week"`
			Days []struct {
				Day   int    `json:"day"`
				Focus string `json:"focus"`
			} `json:"days"`
		} `json:"plan"`
	}
	reply := `{"plan":{"week":1,"days":[{"day":1,"focus":"push"},{"day":2,"focus":"pull"}]}}`
	if err := ExtractJSON(reply, &out); err != nil {
		t.Fatalf("ExtractJSON: %v", err)
	}
	if out.Plan.Week != 1 || len(out.Plan.Days) != 2 || out.Plan.Days[1].Focus != "pull" {
		t.Errorf("got %+v", out)
	}
}
