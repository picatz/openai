//go:build !wasm

package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDownloadNewFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "download")
	for i, status := range []int{206, 200, 200} {
		_, _, err := executeTest(t, []string{"files", "download", "file-X", "--file", path}, "", func(r *http.Request) (*http.Response, error) {
			return fakeResponse(r, status, "application/octet-stream", string(rune('a'+i))), nil
		})
		if (err == nil) != (i == 1) {
			t.Fatal(i, err)
		}
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != "b" {
		t.Fatal(string(b), err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatal(entries, err)
	}
}

func TestRemoteFileProfile(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/files" || r.Header.Get("Authorization") != "Bearer selected" || r.Header.Get("OpenAI-Project") != "project" {
			t.Error("wrong endpoint or credentials")
		}
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"object":"list","data":[]}`))
	}))
	defer server.Close()
	t.Setenv("OPENAI_BASE_URL", "invalid")
	t.Setenv("OPENAI_API_KEY", "ambient")
	t.Setenv("OPENAI_PROFILE_DEV_BASE_URL", server.URL+"/v1")
	t.Setenv("OPENAI_PROFILE_DEV_API_KEY", "selected")
	t.Setenv("OPENAI_PROFILE_DEV_PROJECT_ID", "project")
	cmd := newRootCommand()
	cmd.SetArgs([]string{"files", "list", "--profile", "dev"})
	if err := cmd.ExecuteContext(t.Context()); err != nil {
		t.Fatal(err)
	}
}
