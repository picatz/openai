//go:build !wasm

package main

import (
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestTranscriptTransfer(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir, "--base-url", "https://example.test/v1"), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil })
		return strings.TrimSpace(out), err
	}
	const raw = `{"version":1,"api":"chat","model":"demo","endpoint":"https://example.test/v1/","messages":[{"role":"system","content":"brief"},{"role":"user","content":"question"},{"role":"assistant","content":"answer"}]}`
	id, err := run(raw, "sessions", "import")
	if err != nil {
		t.Fatal(err)
	}
	data, err := run("", "sessions", "export", id)
	if err != nil || strings.Contains(data, "revision") || !strings.Contains(data, "brief") {
		t.Fatal(data, err)
	}
	if out, err := run(data, "dots", "import", "copy"); err != nil || out != "copy" {
		t.Fatal(out, err)
	}
	if _, err := run(strings.Replace(data, "brief", "changed", 1), "dots", "import", "copy"); err == nil {
		t.Fatal("overwrote Dot")
	}
	if got, err := run("", "dots", "export", "copy"); err != nil || got != data {
		t.Fatal(got, err)
	}
	for _, bad := range []string{strings.Replace(data, "example.test", "other.test", 1), strings.Replace(data, "assistant", "system", 1), strings.Replace(data, `"version":`, `"responses_items":[],"version":`, 1), raw + raw} {
		if _, err := run(bad, "sessions", "import"); err == nil {
			t.Fatal(bad)
		}
	}
}

func TestTranscriptFile(t *testing.T) {
	dir := t.TempDir()
	output := t.TempDir()
	run := func(args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir), "", nil)
		return out, err
	}
	if _, err := run("dots", "create", "writer", "--instructions", "private"); err != nil {
		t.Fatal(err)
	}
	want, err := run("dots", "export", "writer")
	if err != nil || !strings.Contains(want, "private") {
		t.Fatal("missing transcript", err)
	}
	path := filepath.Join(output, "backup.json")
	if out, err := run("dots", "export", "writer", "--file", path); err != nil || out != "" {
		t.Fatal("unexpected output or error", err)
	}
	if info, err := os.Stat(path); err != nil || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
		t.Fatal("expected private file", err)
	}
	data, err := os.ReadFile(path)
	if err != nil || string(data) != want {
		t.Fatal("file differs from stdout", err)
	}
	id, _, err := executeTest(t, []string{"sessions", "import", "--history-dir", dir}, string(data), nil)
	if err != nil {
		t.Fatal(err)
	}
	id = strings.TrimSpace(id)
	if err := os.WriteFile(path, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := run("sessions", "export", id, "--file", path); err == nil || out != "" {
		t.Fatal("existing file accepted")
	}
	if data, err := os.ReadFile(path); err != nil || string(data) != "keep" {
		t.Fatal("changed existing file")
	}
	if entries, err := os.ReadDir(output); err != nil || len(entries) != 1 {
		t.Fatal("temporary file left behind", err)
	}
	if got, err := run("sessions", "export", id, "--file", "-"); err != nil || got != want {
		t.Fatal("stdout mismatch", err)
	}
}
