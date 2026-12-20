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
