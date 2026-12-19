package tests

import (
	"testing"

	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/chat/storage"
)

func BackendSuite(t *testing.T, backend storage.Backend[string, string]) {
	t.Helper()
	checkBackend(t, backend, func(s string) string { return s }, func(s string) string { return s })
}

func MessageBackendSuite(t *testing.T, b storage.Backend[string, openai.ChatCompletionMessage]) {
	t.Helper()
	checkBackend(t, b, func(s string) openai.ChatCompletionMessage {
		return openai.ChatCompletionMessage{Role: "user", Content: s}
	}, func(m openai.ChatCompletionMessage) string { return m.Content })
}

func checkBackend[V any](t *testing.T, b storage.Backend[string, V], value func(string) V, content func(V) string) {
	t.Helper()
	ctx := t.Context()
	pairs := []struct{ key, text string }{{"hello", "world"}, {"hello again", "world2"}}
	for _, p := range pairs {
		if err := b.Set(ctx, p.key, value(p.text)); err != nil {
			t.Fatal(err)
		}
		v, ok, err := b.Get(ctx, p.key)
		if err != nil {
			t.Fatal(err)
		}
		if !ok || content(v) != p.text {
			t.Fatalf("Get(%q) = (%q, %t), want (%q, true)", p.key, content(v), ok, p.text)
		}
	}
	// The newest entry comes first. A missing or empty page should fail too.
	var token *string
	for i := len(pairs) - 1; i >= 0; i-- {
		entries, next, err := b.List(ctx, storage.PageSize(1), token)
		if err != nil {
			t.Fatal(err)
		}
		count := 0
		for k, v := range entries {
			count++
			if k != pairs[i].key || content(v) != pairs[i].text {
				t.Fatalf("got (%q, %q), want (%q, %q)", k, content(v), pairs[i].key, pairs[i].text)
			}
		}
		if count != 1 || (next != nil) != (i > 0) {
			t.Fatalf("page for %q has %d entries, has next = %t", pairs[i].key, count, next != nil)
		}
		token = next
	}
}
