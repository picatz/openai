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

	"github.com/picatz/openai/internal/chatgpt"
)

func TestPlanIsolation(t *testing.T) {
	home := t.TempDir()
	for _, k := range []string{"XDG_CONFIG_HOME", "HOME", "AppData"} {
		t.Setenv(k, home)
	}
	t.Setenv("OPENAI_API_KEY", "unrelated")
	t.Setenv("OPENAI_PROJECT_ID", "other")
	t.Setenv("OPENAI_CUSTOM_HEADERS", "X-Private: other")
	dir, err := chatgpt.Directory()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	data := `{"Host":"test","Accounts":{"default":{"Subject":"user","ClientID":"id","AccessToken":"plan-token","Expiry":"2099-01-01T00:00:00Z","Scopes":["chatgpt.tokens.use.direct","resource.invoke"]}}}`
	if err := os.WriteFile(filepath.Join(dir, "accounts.json"), []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	old := http.DefaultTransport
	t.Cleanup(func() { http.DefaultTransport = old })
	calls := 0
	http.DefaultTransport = roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Header.Get("Authorization") != "Bearer plan-token" || r.Header.Get("OpenAI-Project") != "" || r.Header.Get("X-Private") != "" {
			t.Error("incorrect credentials")
		}
		switch r.URL.String() {
		case "https://api.openai.com/v1/models":
			return fakeResponse(r, 200, "application/json", `{"models":[{"slug":"shown","display_name":"Shown","visibility":"list"},{"slug":"hidden","visibility":"hidden"}]}`), nil
		case "https://api.openai.com/v1/responses":
			b, err := io.ReadAll(r.Body)
			if err != nil {
				t.Fatal(err)
			}
			var payload map[string]any
			if json.Unmarshal(b, &payload) != nil || payload["store"] != false || payload["stream"] != true || payload["model"] != "shown" {
				t.Fatalf("invalid request %s", b)
			}
			if _, ok := payload["input"].([]any); !ok {
				t.Fatal("expected input array")
			}
			if calls == 3 && !strings.Contains(string(b), `"role":"developer"`) {
				t.Fatal("expected developer instruction")
			}
			return fakeResponse(r, 200, "text/event-stream", "data: "+`{"type":"response.output_text.delta","delta":"hello world"}`+"\n\ndata: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n"), nil
		}
		t.Fatal("unexpected endpoint")
		return nil, nil
	})
	run := func(args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, args, "", nil)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	if out := run("auth", "models"); out != "shown\tShown\n" {
		t.Fatal(out)
	}
	if out := run("responses", "create", "--chatgpt", "default", "--model", "shown", "hi"); out != "hello world\n" {
		t.Fatal(out)
	}
	run("dots", "create", "editor", "--chatgpt", "default", "--instructions", "Edit", "--model", "shown")
	if out := run("dots", "chat", "editor", "--chatgpt", "default", "hello"); out != "hello world\n" {
		t.Fatal(out)
	}
	if out := run("dots", "list", "-o", "json"); strings.TrimSpace(out) != "[]" {
		t.Fatal("plan Dot leaked into standard history")
	}
	for _, args := range [][]string{
		{"responses", "create", "hi", "--model", "shown", "--base-url", "https://elsewhere.invalid/"},
		{"responses", "delete", "resp_example"},
		{"dots", "create", "test", "--model", "shown", "--api", "chat"},
		{"live", "--check"}, {"decisions", "predicate", "text"}, {"chat", "hello"},
	} {
		if _, _, err := executeTest(t, append(args, "--chatgpt", "default"), "", nil); err == nil {
			t.Fatalf("accepted %v", args)
		}
	}
	if preview := run("dots", "delete", "editor", "--chatgpt", "default"); !strings.Contains(preview, "--if-revision 2") {
		t.Fatal(preview)
	}
	flags := confirmDelete(t, run("dots", "delete", "editor", "--chatgpt", "default", "-o", "json"))
	run(append([]string{"dots", "delete", "editor", "--chatgpt", "default"}, flags...)...)
	if out := run("dots", "list", "--chatgpt", "default", "-o", "json"); strings.TrimSpace(out) != "[]" {
		t.Fatal(out)
	}
	if calls != 3 {
		t.Fatalf("unexpected network calls: %d", calls)
	}
}
