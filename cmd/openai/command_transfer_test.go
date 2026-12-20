//go:build !wasm

package main

import (
	"archive/tar"
	"io"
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

func TestPortableFiles(t *testing.T) {
	dir := t.TempDir()
	run := func(ok bool, input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		if (err == nil) != ok {
			t.Fatal(args, err)
		}
		return out
	}
	run(true, "", "dots", "create", "editor")
	run(true, "private π\n", "dots", "files", "add", "editor", "a.txt")
	archive := run(true, "", "dots", "export", "editor", "--include-files")
	run(false, archive, "sessions", "import")
	run(false, strings.Replace(archive, "a.txt", "../a", 1), "sessions", "import", "--include-files")
	run(false, strings.Replace(archive, `"version":2`, `"version":1`, 1), "sessions", "import", "--include-files")
	id := strings.TrimSpace(run(true, archive, "sessions", "import", "--include-files"))
	if got := run(true, "", "sessions", "files", "read", id, "a.txt"); got != "private π\n" {
		t.Fatal(got)
	}
	if strings.Contains(run(true, "", "sessions", "export", id), "private") {
		t.Fatal("default export leaked snapshots")
	}
}

func TestSessionSearchFork(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(append([]string{"sessions"}, args...), "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil })
		if err != nil {
			t.Fatal(err)
		}
		return strings.TrimSpace(out)
	}
	id := run(`{"version":1,"api":"chat","model":"example","endpoint":"https://api.openai.com/v1/","messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Release notes"}]}`, "import")
	run("private", "files", "add", id, "notes.txt")
	if run("", "search", "release NOTES", "--ids-only") != id || run("", "search", "private", "--ids-only") != "" {
		t.Fatal("search scope")
	}
	fork := run("", "fork", id)
	if id == fork || run("", "export", fork) != run("", "export", id) || run("", "files", "list", fork) != "" {
		t.Fatal("unexpected fork")
	}
	other := run("", "fork", id, "--include-files")
	if run("", "files", "read", other, "notes.txt") != "private" {
		t.Fatal("missing file")
	}
}

func TestDotBackup(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(t.TempDir(), "dots.tar")
	run := func(ok bool, input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(append([]string{"dots"}, args...), "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("network"); return nil, nil })
		if (err == nil) != ok {
			t.Fatal(args, err)
		}
		return out
	}
	run(true, "", "create", "editor")
	run(true, "", "create", "other", "--base-url", "https://other.invalid")
	run(true, "private", "files", "add", "editor", "a")
	run(true, "", "backup", "--file", path, "--include-files")
	run(false, "", "backup", "--file", path)
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tr := tar.NewReader(f)
	h, err := tr.Next()
	if err != nil || h.Name != "editor.json" || h.Mode != 0600 {
		t.Fatal(h, err)
	}
	data, err := io.ReadAll(tr)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = tr.Next(); err != io.EOF {
		t.Fatal(err)
	}
	run(true, string(data), "import", "copy", "--include-files")
	if run(true, "", "files", "read", "copy", "a") != "private" {
		t.Fatal("lost snapshot")
	}
	if err := os.WriteFile(filepath.Join(dir, "dots", "bad.json"), []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	run(false, "", "backup", "--file", path+".bad")
	if _, err := os.Stat(path + ".bad"); !os.IsNotExist(err) {
		t.Fatal("published partial archive")
	}
}

func TestRecentSessionFork(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) (string, error) {
		out, _, err := executeTest(t, append(append([]string{"sessions"}, args...), "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil })
		return strings.TrimSpace(out), err
	}
	id, err := run(`{"version":1,"api":"chat","model":"example","endpoint":"https://api.openai.com/v1/","messages":[{"role":"system","content":"rule"},{"role":"user","content":"old"},{"role":"assistant","content":"old reply"},{"role":"user","content":"recent"},{"role":"assistant","content":"latest"}]}`, "import")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := run("", "fork", id, "--last-turns", "0"); err == nil {
		t.Fatal("accepted zero")
	}
	fork, err := run("", "fork", id, "--last-turns", "1")
	if err != nil {
		t.Fatal(err)
	}
	out, err := run("", "export", fork)
	if err != nil || strings.Contains(out, "old") || !strings.Contains(out, "rule") || !strings.Contains(out, "recent") || !strings.Contains(out, "latest") {
		t.Fatal(out, err)
	}
}
