//go:build !wasm

package main

import (
	"encoding/json"
	"net/http"
	"strconv"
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
	confirmation := confirmDelete(t, run("dots", "delete", "editor", "-o", "json"))
	run(append([]string{"dots", "delete", "editor"}, confirmation...)...)
	run("dots", "create", "editor")
	for _, flags := range [][]string{{"--apply"}, {"--apply", "--if-revision", "1"}, confirmation} {
		args := append([]string{"dots", "delete", "editor", "--history-dir", dir, "--base-url", "https://test.invalid/v1"}, flags...)
		if _, _, err := executeTest(t, args, "", nil); err == nil {
			t.Fatal("deleted replacement", flags)
		}
	}
	run("daemon", "serve", "--drain")
	if !strings.Contains(run("dots", "show", "-o", "json"), "replaced") {
		t.Fatal("missing failure")
	}
}

func confirmDelete(t *testing.T, preview string) []string {
	t.Helper()
	var p struct {
		Created  string
		Revision int
		Deleted  bool
	}
	if err := json.Unmarshal([]byte(preview), &p); err != nil || p.Deleted || p.Created == "" || p.Revision < 1 {
		t.Fatal(preview, err)
	}
	return []string{"--apply", "--if-revision", strconv.Itoa(p.Revision), "--if-created", p.Created}
}

func TestSessionDeleteRequiresRevision(t *testing.T) {
	dir := t.TempDir()
	run := func(args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir), `{"version":1,"endpoint":"https://api.openai.com/v1/","api":"chat","model":"demo","messages":[]}`, nil)
		return strings.TrimSpace(out), err
	}
	id, err := run("sessions", "import")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = run("sessions", "delete", id, "--apply"); err == nil {
		t.Fatal("unchecked deletion")
	}
	if _, err = run("sessions", "delete", id, "--apply", "--if-revision", "2"); err == nil {
		t.Fatal("stale deletion")
	}
	if _, err = run("sessions", "delete", id, "--apply", "--if-revision", "1"); err != nil {
		t.Fatal(err)
	}
}
