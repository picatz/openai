package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestNativeCommandsNeverBecomePrompts(t *testing.T) {
	for _, name := range []string{"audio", "auth", "assistant", "codex", "daemon", "doctor", "dots", "image", "live", "org", "sessions", "workspace"} {
		out, _, err := executeTest(t, []string{name, "private"}, "", func(r *http.Request) (*http.Response, error) {
			t.Fatal("unexpected request", r.URL)
			return nil, nil
		})
		if err == nil || !strings.Contains(err.Error(), "native CLI") || out != "" {
			t.Errorf("%s: out=%q err=%v", name, out, err)
		}
	}
}

func TestStatelessChat(t *testing.T) {
	out, _, err := executeTest(t, []string{"chat", "hello"}, "", func(r *http.Request) (*http.Response, error) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Fatal(r.URL)
		}
		return fakeResponse(r, 200, "application/json", `{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`), nil
	})
	if err != nil || out != "hi\n" {
		t.Fatal(out, err)
	}
}
