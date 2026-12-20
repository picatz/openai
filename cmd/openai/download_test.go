//go:build !wasm

package main

import (
	"io"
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

func TestStreamFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "input.jsonl")
	if err := os.WriteFile(path, []byte("test"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 17<<20); err != nil {
		t.Fatal(err)
	}
	out, _, err := executeTest(t, []string{"files", "upload", "--file", path, "--purpose", "batch"}, "", func(r *http.Request) (*http.Response, error) {
		if r.ContentLength < 17<<20 || r.GetBody != nil || r.Header.Get("Authorization") != "Bearer synthetic-key" {
			t.Fatal("unexpected request")
		}
		reader, err := r.MultipartReader()
		if err != nil {
			t.Fatal(err)
		}
		part, err := reader.NextPart()
		if err != nil {
			t.Fatal(err)
		}
		purpose, err := io.ReadAll(part)
		if err != nil || string(purpose) != "batch" {
			t.Fatal(string(purpose), err)
		}
		part, err = reader.NextPart()
		if err != nil || part.FileName() != "input.jsonl" {
			t.Fatal(err)
		}
		n, err := io.Copy(io.Discard, part)
		if err != nil || n != 17<<20 {
			t.Fatal(n, err)
		}
		return fakeResponse(r, 200, "application/json", fileFixture), nil
	})
	if err != nil || out != "file-X\n" {
		t.Fatal(err, out)
	}
}
