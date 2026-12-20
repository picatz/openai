//go:build !wasm

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/dotrun"
)

func TestBackgroundRun(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "local-test-key")
	dir := t.TempDir()
	release := make(chan struct{})
	requests := make(chan string, 2)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		select {
		case requests <- string(body):
		case <-r.Context().Done():
			return
		}
		select {
		case <-release:
		case <-r.Context().Done():
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n")
	}))
	defer server.Close()
	unblock := func() {
		select {
		case <-release:
		default:
			close(release)
		}
	}
	defer unblock()
	call := func(args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir, "--base-url", server.URL+"/v1/"), "private prompt", nil)
		if err != nil {
			t.Fatal(args, out, err)
		}
		return strings.TrimSpace(out)
	}
	call("dots", "create", "editor")
	defer call("daemon", "stop")
	id := call("dots", "run", "editor", "--then", "edit, please", "--if-revision", "1")
	select {
	case first := <-requests:
		if !strings.Contains(first, "private prompt") {
			t.Fatal(first)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("missing request")
	}
	if rows := call("dots", "runs", "editor", "-o", "json"); !strings.Contains(rows, id) || strings.Contains(rows, "private prompt") || strings.Contains(rows, "local-test-key") {
		t.Fatal(rows)
	}
	unblock()
	if reply := call("dots", "wait", id, "--timeout", "15s"); reply != "hello world" {
		t.Fatal(reply)
	}
	select {
	case next := <-requests:
		if !strings.Contains(next, "hello world") || !strings.Contains(next, "edit, please") {
			t.Fatal(next)
		}
	default:
		t.Fatal("no follow-up")
	}
	var result struct {
		dotrun.Run
		Replies []string `json:"replies"`
	}
	if err := json.Unmarshal([]byte(call("dots", "show", "-o", "json")), &result); err != nil || result.ID != id || len(result.Replies) != 2 || result.Completed != 2 {
		t.Fatal(result, err)
	}
}

func TestQueuedRun(t *testing.T) {
	dir := t.TempDir()
	call := func(args ...string) (string, error) {
		out, _, err := executeTest(t, append([]string{"dots", "--history-dir", dir}, args...), "", nil)
		return strings.TrimSpace(out), err
	}
	if _, err := call("create", "editor"); err != nil {
		t.Fatal(err)
	}
	id, err := call("run", "editor", "draft", "--queue-only")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := call("wait", id); err == nil || !strings.Contains(err.Error(), "daemon start") {
		t.Fatal(err)
	}
	if _, err := call("cancel", id); err != nil {
		t.Fatal(err)
	}
	if _, err := call("wait", id); err == nil || !strings.Contains(err.Error(), "cancelled") {
		t.Fatal(err)
	}
	if out, err := call("show"); err != nil || !strings.Contains(out, "cancelled") {
		t.Fatal(out, err)
	}
}

func TestPreviewAndRevisionGuard(t *testing.T) {
	dir := t.TempDir()
	call := func(args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir), "", func(r *http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		return strings.TrimSpace(out), err
	}
	if _, err := call("dots", "create", "editor", "--instructions", "sensitive instructions"); err != nil {
		t.Fatal(err)
	}
	out, err := call("dots", "run", "editor", "private prompt", "--then", "revise", "--web-search", "--dry-run", "-o", "json")
	if err != nil || strings.Contains(out, "private") || strings.Contains(out, "sensitive") || !strings.Contains(out, `"revision":1`) || !strings.Contains(out, `"steps":2`) || !strings.Contains(out, `"provider_tools":["web_search"]`) || !strings.Contains(out, `"local_tools":[]`) {
		t.Fatal(out, err)
	}
	var preview struct {
		Created string `json:"dot_created"`
	}
	if err := json.Unmarshal([]byte(out), &preview); err != nil || preview.Created == "" {
		t.Fatal(out, err)
	}
	if _, err := call("dots", "run", "editor", "draft", "--if-created", "2000-01-01T00:00:00Z", "--if-revision", "1", "--queue-only"); err == nil || !strings.Contains(err.Error(), "creation time") {
		t.Fatal("unexpected result", err)
	}
	if _, err := call("dots", "run", "editor", "draft", "--dry-run", "--timeout", "0"); err == nil {
		t.Fatal("unbounded preview succeeded")
	}
	if _, err := call("dots", "run", "editor", "draft", "--if-revision", "2"); err == nil {
		t.Fatal("stale submission succeeded")
	}
	if _, err := os.Stat(filepath.Join(dir, "dot-runs")); !os.IsNotExist(err) {
		t.Fatal("preview created a queue", err)
	}
	id, err := call("dots", "run", "editor", "draft", "--if-revision", "1", "--if-created", preview.Created, "--queue-only")
	if err != nil {
		t.Fatal(err)
	}
	store := conversation.NamedStore(filepath.Join(dir, "dots"))
	s, err := store.Load("editor")
	if err != nil {
		t.Fatal(err)
	}
	if err := store.Save(&s); err != nil {
		t.Fatal(err)
	}
	if _, err := call("daemon", "serve", "--drain"); err != nil {
		t.Fatal(err)
	}
	if out, err := call("dots", "show", id); err != nil || !strings.Contains(out, "changed since review") {
		t.Fatal(out, err)
	}
}
