package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestOfflineBuildAndTools(t *testing.T) {
	t.Setenv("OPENAI_BASE_URL", "invalid")
	offline := func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil }
	for _, args := range [][]string{{"--version"}, {"version"}, {"version", "-o", "json"}, {"tools", "output", "call_1"}} {
		out, _, err := executeTest(t, args, "hello", offline)
		if err != nil || out == "" {
			t.Fatal(args, out, err)
		}
		if args[0] != "tools" && !strings.Contains(out, "github.com/picatz/openai") {
			t.Fatal(out)
		}
		if len(args) == 3 && !json.Valid([]byte(out)) {
			t.Fatal(out)
		}
	}
	for _, flag := range []string{"--model=x", "--base-url=https://example.invalid", "--web-search", "--stream", "--timeout=5s", "--output=foo"} {
		if out, _, err := executeTest(t, []string{"tools", "output", "call_1", flag}, "hello", offline); err == nil || out != "" {
			t.Fatal(flag, out, err)
		}
	}
}
