//go:build !wasm

package main

import (
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestWorkspaceAgents(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "admin")
	t.Setenv("AGENT_ACCESS_TOKEN", "")
	offline := func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil }
	args := []string{"agents", "trigger", "agtch_12", "private", "--conversation-key", "thread", "--idempotency-key", "event"}
	out, err := workspaceCall(t, offline, args...)
	if err != nil || !strings.Contains(out, `"preview":true`) || strings.Contains(out, "private") {
		t.Fatal(out, err)
	}
	args = append(args, "--apply")
	if _, err := workspaceCall(t, offline, args...); err == nil {
		t.Fatal("accepted missing token")
	}
	t.Setenv("AGENT_ACCESS_TOKEN", "agent")
	for _, bad := range [][]string{{"trigger", "agtch_../bad", "hello", "--apply"}, {"trigger", "agtch_x", "hello", "--idempotency-key", "key\nx", "--apply"}, {"status", "agtch_12", "apirun_../x"}} {
		if _, err := workspaceCall(t, offline, append([]string{"agents"}, bad...)...); err == nil {
			t.Fatal(bad)
		}
	}
	const base = "https://api.chatgpt.com/v1/workspace_agents/agtch_12/"
	transport := func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Authorization") != "Bearer agent" {
			t.Fatal("wrong credential")
		}
		if r.Method == "POST" {
			b, err := io.ReadAll(r.Body)
			if err != nil || string(b) != `{"input":"private","conversation_key":"thread"}` || r.Header.Get("OpenAI-Beta") != "workspace_agent_runs=v1" || r.Header.Get("Idempotency-Key") != "event" || r.URL.String() != base+"trigger" {
				t.Fatal(r.URL, string(b), err)
			}
			return fakeResponse(r, 202, "application/json", `{"conversation_url":"https://chatgpt.com/c/123","agent_trigger_run_id":"apirun_42"}`), nil
		}
		if r.Method != "GET" || r.URL.String() != base+"runs/apirun_42" || r.Header.Get("OpenAI-Beta") != "" {
			t.Fatal(r.URL)
		}
		return fakeResponse(r, 200, "application/json", `{"object":"workspace_agent.trigger_run","id":"apirun_42","api_trigger_id":"agtch_12","status":"suspended"}`), nil
	}
	out, err = workspaceCall(t, transport, args...)
	if err != nil || !strings.Contains(out, "apirun_42") {
		t.Fatal(out, err)
	}
	out, err = workspaceCall(t, transport, "agents", "status", "agtch_12", "apirun_42")
	if err != nil || !strings.Contains(out, "suspended") {
		t.Fatal(out, err)
	}
	for _, body := range []string{`{"conversation_url":"https://evil.example/c/123","agent_trigger_run_id":"apirun_42"}`, `{"error":"sensitive"}`} {
		out, err = workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			return fakeResponse(r, 202, "application/json", body), nil
		}, args...)
		if err == nil || strings.Contains(err.Error()+out, "sensitive") {
			t.Fatal(out, err)
		}
	}
}
