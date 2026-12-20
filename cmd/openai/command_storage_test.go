//go:build !wasm

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStorageInspect(t *testing.T) {
	root := t.TempDir()
	for _, rel := range []string{"private.json", "chatgpt/account/dots/private.json", "dot-runs/scope/history/private.json", "dot-runs/scope/pending/private.json", "dot-runs/scope/private.input", "dot-runs/scope/private.1.reply", "unrelated/private.json", "unused.lock"} {
		path := filepath.Join(root, rel)
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("secret"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(filepath.Join(root, "unrelated"), filepath.Join(root, "dots")); err != nil {
		t.Log(err)
	}
	t.Setenv("OPENAI_BASE_URL", "broken")
	out, _, err := executeTest(t, []string{"storage", "inspect", "--history-dir", root, "-o", "json"}, "", nil)
	var u historyUsage
	if err != nil || json.Unmarshal([]byte(out), &u) != nil || u.Total != (fileUsage{6, 36}) || u.Dots.Files != 1 || u.Runs.Files != 2 || strings.Contains(out, "secret") || strings.Contains(out, "private") {
		t.Fatal(out, err)
	}
}

func TestStorageCheck(t *testing.T) {
	dir := t.TempDir()
	call := func(args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir, "-o", "json"), "", nil)
		return out, err
	}
	if _, err := call("dots", "create", "valid", "--instructions", "private"); err != nil {
		t.Fatal(err)
	}
	t.Setenv("OPENAI_BASE_URL", "broken")
	for _, name := range []string{"dots/secret.json", "profiles/lab/broken.json", "dot-runs/scope/history/run.json"} {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte("private"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	out, err := call("storage", "check")
	if err == nil || strings.TrimSpace(out) != `{"checked":3,"invalid":2}` {
		t.Fatal(out, err)
	}
	out, err = call("storage", "check", "--profile", "lab", "--details")
	if err == nil || strings.TrimSpace(out) != `{"checked":1,"invalid":1,"invalid_paths":["broken.json"]}` {
		t.Fatal(out, err)
	}
	out, err = call("storage", "check", "--profile", "absent")
	if err != nil || strings.TrimSpace(out) != `{"checked":0,"invalid":0}` {
		t.Fatal(out, err)
	}
	if _, err := os.Stat(filepath.Join(dir, "profiles", "absent")); !os.IsNotExist(err) {
		t.Fatal("created history")
	}
	if b, err := os.ReadFile(filepath.Join(dir, "dots", "secret.json")); err != nil || string(b) != "private" {
		t.Fatal("changed corrupt record")
	}
}

func TestPartialHistory(t *testing.T) {
	root := t.TempDir()
	run := func(input string, args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", root), input, nil)
		return out, err
	}
	if _, err := run("", "dots", "create", "healthy"); err != nil {
		t.Fatal(err)
	}
	data, err := run("", "dots", "export", "healthy")
	if err != nil {
		t.Fatal(err)
	}
	id, err := run(data, "sessions", "import")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ kind, dir, want string }{{"sessions", root, strings.TrimSpace(id)}, {"dots", filepath.Join(root, "dots"), "healthy"}} {
		if err := os.WriteFile(filepath.Join(tc.dir, "private.json"), []byte("{"), 0600); err != nil {
			t.Fatal(err)
		}
		out, err := run("", tc.kind, "list", "-o", "json")
		if err == nil || strings.Contains(err.Error(), "private") || !strings.Contains(err.Error(), "1 unreadable") || !json.Valid([]byte(out)) || !strings.Contains(out, tc.want) {
			t.Fatal(out, err)
		}
	}
}
