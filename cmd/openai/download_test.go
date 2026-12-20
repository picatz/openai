//go:build !wasm

package main

import (
	"net/http"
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
