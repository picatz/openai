//go:build !wasm

package main

import (
	"bytes"
	"net/http"
	"strings"
	"testing"
)

func TestOrgInventory(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "inference")
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	t.Setenv("OPENAI_PROJECT_ID", "project")
	for _, kind := range []string{"projects", "users", "invites"} {
		app := &application{output: "text"}
		var stdout, stderr bytes.Buffer
		cmd := newOrgCommand(app, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Host != "api.openai.com" || r.URL.Scheme != "https" || r.Method != "GET" || r.URL.Path != "/v1/organization/"+kind || r.Header.Get("Authorization") != "Bearer admin" || r.Header.Get("OpenAI-Project") != "" || r.URL.Query().Get("after") != "previous" || r.URL.Query().Get("limit") != "5" {
				t.Fatal(r.URL)
			}
			return fakeResponse(r, 200, "application/json", `{"data":[{"id":"first","name":"A\nB","role":"reader","email":"a@example.org"}],"has_more":true,"last_id":"first"}`), nil
		}))
		cmd.SetArgs([]string{kind, "list", "--after", "previous", "--limit", "5"})
		cmd.SetOut(&stdout)
		cmd.SetErr(&stderr)
		if err := cmd.ExecuteContext(t.Context()); err != nil || !strings.Contains(stdout.String(), "first") || strings.Count(stdout.String(), "\n") != 2 || !strings.Contains(stderr.String(), "--after") {
			t.Fatal(stdout.String(), stderr.String(), err)
		}
	}
}

func TestOrgIsolation(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "ordinary")
	t.Setenv("OPENAI_ADMIN_KEY", "")
	if _, _, err := executeTest(t, []string{"org", "projects", "list"}, "", nil); err == nil || !strings.Contains(err.Error(), "OPENAI_ADMIN_KEY") {
		t.Fatal(err)
	}
	t.Setenv("OPENAI_ADMIN_KEY", "private")
	if _, _, err := executeTest(t, []string{"org", "users", "list", "--base-url", "https://other.invalid"}, "", nil); err == nil || !strings.Contains(err.Error(), "standard") {
		t.Fatal(err)
	}
	calls := 0
	cmd := newOrgCommand(&application{output: "json"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
		calls++
		res := fakeResponse(r, 302, "application/json", `{"error":{"message":"private"}}`)
		res.Header.Set("Location", "https://api.openai.com/unexpected")
		return res, nil
	}))
	cmd.SetArgs([]string{"users", "list"})
	cmd.SilenceUsage = true
	cmd.SilenceErrors = true
	if err := cmd.ExecuteContext(t.Context()); err == nil || calls != 1 || strings.Contains(err.Error(), "private") {
		t.Fatal(err, calls)
	}
}

func TestOrgAccessReviews(t *testing.T) {
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	for _, tc := range []struct {
		args       []string
		path, want string
	}{
		{[]string{"users", "list", "--project", "proj_42"}, "projects/proj_42/users", "owner"},
		{[]string{"identity-providers", "list"}, "workload_identity_providers", "https://issuer.example"},
	} {
		var out, hint bytes.Buffer
		cmd := newOrgCommand(&application{output: "text"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Path != "/v1/organization/"+tc.path || r.Header.Get("Authorization") != "Bearer admin" || r.URL.Query().Get("after") != "previous" {
				t.Fatal(r.URL)
			}
			return fakeResponse(r, 200, "application/json", `{"data":[{"id":"one","role":"owner","enabled":true,"issuer":"https://issuer.example"}],"has_more":true,"last_id":"one"}`), nil
		}))
		cmd.SetArgs(append(tc.args, "--after", "previous"))
		cmd.SetOut(&out)
		cmd.SetErr(&hint)
		if err := cmd.ExecuteContext(t.Context()); err != nil || !strings.Contains(out.String(), tc.want) || !strings.Contains(hint.String(), `--after "one"`) {
			t.Fatal(err, out.String(), hint.String())
		}
	}
}
