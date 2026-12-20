//go:build !wasm

package main

import (
	"bytes"
	"encoding/json"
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
	t.Setenv("OPENAI_PROFILE_DEV_PROJECT_ID", "")
	t.Setenv("OPENAI_PROFILE_DEV_ORG_ID", "")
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
	run("dots", "create", "writer", "--profile", "dev", "--model", "chosen")
	if out := run("dots", "inspect", "writer", "--profile", "dev", "-o", "json"); !strings.Contains(out, `"model":"chosen"`) {
		t.Fatal(out)
	}
	if out := run("storage", "inspect", "-o", "json"); !strings.Contains(out, `"dots":{"files":2`) {
		t.Fatal(out)
	}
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

func TestProfileRejectsRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("followed profile redirect") }))
	defer target.Close()
	redirect := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer redirect.Close()
	t.Setenv("OPENAI_PROFILE_LOCAL_BASE_URL", redirect.URL)
	cmd := newRootCommand()
	cmd.SetArgs([]string{"models", "list", "--profile", "local"})
	if err := cmd.ExecuteContext(t.Context()); err == nil {
		t.Fatal("accepted redirect")
	}
}

func TestProfileDiagnostics(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OPENAI_PROFILE_TEST_BASE_URL", "")
	t.Setenv("OPENAI_PROFILE_TEST_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "ambient")
	run := func(ok bool, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--profile", "test", "--history-dir", dir, "-o", "json"), "", nil)
		if (err == nil) != ok || strings.Contains(out, "ambient") || strings.Contains(out, "private-value") {
			t.Fatal("unexpected diagnostics", err)
		}
		return out
	}
	if out := run(false, "doctor"); !strings.Contains(out, "OPENAI_PROFILE_TEST_BASE_URL") {
		t.Fatal("no missing endpoint diagnostic")
	}
	if out := run(true, "storage", "inspect"); !strings.Contains(out, `"total":{"files":0`) {
		t.Fatal(out)
	}
	t.Setenv("OPENAI_PROFILE_TEST_BASE_URL", "https://example.test")
	run(false, "doctor", "--require", "api-key")
	t.Setenv("OPENAI_PROFILE_TEST_API_KEY", "private-value")
	run(true, "doctor", "--require", "api-key")
	run(true, "dots", "create", "test")
	if out := run(true, "storage", "inspect"); !strings.Contains(out, `"dots":{"files":1`) {
		t.Fatal(out)
	}
}

func TestCloudResponseRoutes(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "ambient")
	t.Setenv("OPENAI_PROJECT_ID", "ambient")
	t.Setenv("OPENAI_ORG_ID", "ambient")
	for _, tc := range []struct{ path, model string }{
		{"/openai/v1", "openai.gpt-6-luna"},
		{"/v1/projects/sample/locations/global/publishers/openai/v1", "gpt-6-luna"},
	} {
		t.Run(tc.path, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct{ Model string }
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil || request.Model != tc.model || r.URL.Path != tc.path+"/responses" || r.Header.Get("Authorization") != "Bearer scoped" || r.Header.Get("OpenAI-Project") != "" || r.Header.Get("OpenAI-Organization") != "" {
					t.Error("unexpected profile request")
				}
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, responseFixture)
			}))
			defer server.Close()
			t.Setenv("OPENAI_PROFILE_CLOUD_BASE_URL", server.URL+tc.path)
			t.Setenv("OPENAI_PROFILE_CLOUD_MODEL", tc.model)
			t.Setenv("OPENAI_PROFILE_CLOUD_API_KEY", "scoped")
			cmd := newRootCommand()
			cmd.SetOut(new(bytes.Buffer))
			cmd.SetArgs([]string{"responses", "create", "--profile", "cloud", "hello"})
			if err := cmd.ExecuteContext(t.Context()); err != nil {
				t.Fatal(err)
			}
		})
	}
}
