//go:build !wasm

package main

import (
	"bytes"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestProfile(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "ambient")
	t.Setenv("OPENAI_CUSTOM_HEADERS", "X-Private: ambient")
	t.Setenv("OPENAI_ORG_ID", "ambient")
	t.Setenv("OPENAI_PROJECT_ID", "ambient")
	t.Setenv("OPENAI_MODEL", "ambient")
	t.Setenv("OPENAI_BASE_URL", "invalid")
	dir := t.TempDir()
	headers := make(chan http.Header, 4)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			t.Error(r.URL)
		}
		headers <- r.Header.Clone()
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"object":"list","data":[]}`)
	}))
	defer server.Close()
	t.Setenv("OPENAI_PROFILE_DEV_BASE_URL", server.URL+"/v1")
	t.Setenv("OPENAI_PROFILE_DEV_MODEL", "local")
	t.Setenv("OPENAI_PROFILE_DEV_API_KEY", "")
	run := func(args ...string) string {
		t.Helper()
		cmd := newRootCommand()
		var out bytes.Buffer
		cmd.SetOut(&out)
		cmd.SetArgs(append(args, "--history-dir", dir))
		if err := cmd.ExecuteContext(t.Context()); err != nil {
			t.Fatal(args, err)
		}
		return out.String()
	}
	run("--profile", "dev", "models", "list")
	h := <-headers
	for _, k := range []string{"Authorization", "OpenAI-Organization", "OpenAI-Project", "X-Private"} {
		if h.Get(k) != "" {
			t.Errorf("inherited %s", k)
		}
	}
	t.Setenv("OPENAI_PROFILE_DEV_API_KEY", "selected")
	t.Setenv("OPENAI_PROFILE_DEV_PROJECT_ID", "project")
	run("models", "list", "--profile", "dev")
	h = <-headers
	if h.Get("Authorization") != "Bearer selected" || h.Get("OpenAI-Project") != "project" || h.Get("X-Private") != "" {
		t.Fatal("wrong credentials")
	}
	run("dots", "create", "editor", "--profile", "dev")
	if out := run("dots", "list", "--profile", "dev", "-o", "json"); !strings.Contains(out, `"model":"local"`) {
		t.Fatal(out)
	}
	t.Setenv("OPENAI_BASE_URL", server.URL+"/v1")
	if out := run("dots", "list", "-o", "json"); strings.TrimSpace(out) != "[]" {
		t.Fatal(out)
	}
	app := application{profile: "dev", baseURL: server.URL}
	env := app.workerEnv([]string{"OPENAI_API_KEY=ambient", "OPENAI_PROFILE_OTHER_API_KEY=private", "OPENAI_CUSTOM_HEADERS=X-Private: ambient"})
	if !slices.Equal(env, []string{"OPENAI_API_KEY=selected", "OPENAI_PROJECT_ID=project", "OPENAI_BASE_URL=" + server.URL + "/"}) {
		t.Fatal("unexpected worker configuration")
	}
}

func TestProfileConflicts(t *testing.T) {
	t.Setenv("OPENAI_PROFILE_DEV_BASE_URL", "https://example.test/v1")
	t.Setenv("OPENAI_PROFILE_BAD_BASE_URL", "http://remote.test/v1")
	for _, args := range [][]string{{"dots", "list", "--profile", "../dev"}, {"models", "list", "--profile", "bad"}, {"chat", "--profile", "dev", "--base-url", "https://other.test"}, {"dots", "list", "--profile", "dev", "--chatgpt", "me"}, {"workspace", "limits", "--profile", "dev"}} {
		if _, _, err := executeTest(t, args, "", func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil }); err == nil {
			t.Fatal(args)
		}
	}
}
