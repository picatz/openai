//go:build !wasm

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDotResumesAcrossCommands(t *testing.T) {
	for _, api := range []string{"responses", "chat"} {
		t.Run(api, func(t *testing.T) {
			dir := t.TempDir()
			t.Setenv("OPENAI_BASE_URL", "https://custom.invalid/edge/v1/")
			t.Setenv("OPENAI_MODEL", "different-default")
			calls := 0
			transport := func(r *http.Request) (*http.Response, error) {
				calls++
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Fatal(err)
				}
				path := "/edge/v1/responses"
				stream := "data: " + `{"type":"response.completed","response":` + responseFixture + "}\n\n"
				if api == "chat" {
					path = "/edge/v1/chat/completions"
					stream = "data: " + `{"choices":[{"index":0,"delta":{"content":"hello world"},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
				}
				if r.URL.Host != "custom.invalid" || r.URL.Path != path {
					t.Fatalf("wrong URL %s", r.URL)
				}
				text := string(body)
				if !strings.Contains(text, `"model":"my-model"`) || strings.Count(text, "private instruction") != 1 || !strings.Contains(text, "question one") {
					t.Fatalf("bad request %s", text)
				}
				if calls == 2 && (!strings.Contains(text, "hello world") || !strings.Contains(text, "question two")) {
					t.Fatalf("missing replay %s", text)
				}
				return fakeResponse(r, 200, "text/event-stream", stream), nil
			}
			run := func(input string, args ...string) string {
				t.Helper()
				out, _, err := executeTest(t, append([]string{"dots", "--history-dir", dir}, args...), input, transport)
				if err != nil {
					t.Fatal(err)
				}
				return out
			}
			run("", "create", "editor", "--api", api, "--instructions", "private instruction", "--model", "my-model")
			if calls != 0 {
				t.Fatal("create made a request")
			}
			if out := run("", "chat", "editor", "question one", "--stream"); out != "hello world\n" {
				t.Fatal(out)
			}
			out := run("question two", "chat", "editor", "-o", "json")
			if !json.Valid([]byte(out)) || !strings.Contains(out, `"saved":true`) {
				t.Fatal(out)
			}
			out = run("", "list", "-o", "json")
			if !json.Valid([]byte(out)) || strings.Contains(out, "private") || strings.Contains(out, "question") || !strings.Contains(out, "editor") || calls != 2 {
				t.Fatalf("list=%s calls=%d", out, calls)
			}
		})
	}
}

func TestDotProtectsHistory(t *testing.T) {
	dir := t.TempDir()
	run := func(args ...string) error {
		_, _, err := executeTest(t, append([]string{"dots", "--history-dir", dir}, args...), "", func(*http.Request) (*http.Response, error) {
			t.Fatal("unexpected API request")
			return nil, nil
		})
		return err
	}
	if err := run("create", "editor"); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "dots", "editor.json")
	before, err := os.ReadFile(path)
	if err != nil || strings.Contains(string(before), "synthetic-key") {
		t.Fatalf("history: %v", err)
	}
	for _, args := range [][]string{
		{"create", "editor", "--instructions", "overwrite"}, {"create", "../bad"}, {"create", "bad", "--api", "other"},
		{"chat", "editor", "prompt", "--base-url", "https://elsewhere.invalid/v1"},
		{"chat", "editor", "prompt", "--model", "other"}, {"chat", "editor", "--temporary"}, {"chat", "missing", "prompt"},
	} {
		if run(args...) == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	after, err := os.ReadFile(path)
	if err != nil || string(after) != string(before) {
		t.Fatal("history changed")
	}
}

func TestDotSettingsWithoutHistory(t *testing.T) {
	dir := t.TempDir()
	run := func(args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append([]string{"dots", "--history-dir", dir, "-o", "json"}, args...), "", func(r *http.Request) (*http.Response, error) {
			return fakeResponse(r, 200, "text/event-stream", "data: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n"), nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	run("create", "editor", "--instructions", "private instruction", "--model", "original")
	run("chat", "editor", "confidential prompt")
	if out := run("inspect", "editor"); strings.Contains(out, "private") || strings.Contains(out, "confidential") || !strings.Contains(out, `"turns":1`) {
		t.Fatal(out)
	}
	run("create", "copy", "--from", "editor")
	if out := run("inspect", "copy", "--instructions"); !strings.Contains(out, "private instruction") || !strings.Contains(out, `"model":"original"`) || !strings.Contains(out, `"turns":0`) {
		t.Fatal(out)
	}
	data, err := os.ReadFile(filepath.Join(dir, "dots", "copy.json"))
	if err != nil || strings.Contains(string(data), "confidential") || strings.Contains(string(data), "resp_test") {
		t.Fatal(string(data), err)
	}
	run("create", "blank", "--from", "editor", "--instructions=", "--model", "different")
	if out := run("inspect", "blank", "--instructions"); strings.Contains(out, "private") || !strings.Contains(out, "different") {
		t.Fatal(out)
	}
}

func TestDotInstructionsStdin(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append([]string{"dots", "--history-dir", dir}, args...), input, nil)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	run("", "create", "source", "--instructions", "original")
	const input = "private\nnotes\n"
	if out := run(input, "create", "copy", "--from", "source", "--instructions-stdin"); strings.Contains(out, "private") {
		t.Fatal("echoed instructions")
	}
	if out := run("", "inspect", "copy", "--instructions", "-o", "json"); !strings.Contains(out, `"instructions":"private\nnotes\n"`) {
		t.Fatal(out)
	}
}
