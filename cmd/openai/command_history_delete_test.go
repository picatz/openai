//go:build !wasm

package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestReplacedDotDoesNotReceiveQueuedInput(t *testing.T) {
	dir := t.TempDir()
	run := func(args ...string) string {
		out, _, err := executeTest(t, append(args, "--history-dir", dir, "--base-url", "https://test.invalid/v1"), "", func(*http.Request) (*http.Response, error) {
			t.Fatal("sent queued input to replacement")
			return nil, nil
		})
		if err != nil {
			t.Fatal(args, err)
		}
		return out
	}
	run("dots", "create", "editor")
	run("dots", "run", "editor", "private", "--queue-only")
	if !strings.Contains(run("dots", "delete", "editor"), "--apply") {
		t.Fatal("missing preview")
	}
	run("dots", "delete", "editor", "--apply", "--if-revision", "1")
	run("dots", "create", "editor")
	run("daemon", "serve", "--drain")
	if !strings.Contains(run("dots", "show", "-o", "json"), "replaced") {
		t.Fatal("missing failure")
	}
}
