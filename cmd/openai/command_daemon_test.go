//go:build !wasm

package main

import (
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/dotrun"
)

func TestDaemonDrain(t *testing.T) {
	dir := t.TempDir()
	store := conversation.NamedStore(filepath.Join(dir, "dots"))
	const endpoint = "https://unit.invalid/v1/"
	s := conversation.New(conversation.Responses, endpoint, "model")
	s.ID = "editor"
	if err := store.Save(&s); err != nil {
		t.Fatal(err)
	}
	app := application{historyDir: dir, baseURL: endpoint}
	q, err := app.runQueue()
	if err != nil {
		t.Fatal(err)
	}
	j := dotrun.Job{Dot: s.ID, Model: s.Model, API: s.API, Timeout: time.Minute}
	r, err := q.Enqueue(t.Context(), j, []string{"hello", "again"})
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	_, _, err = executeTest(t, []string{"daemon", "serve", "--drain", "--base-url", endpoint, "--history-dir", dir}, "", func(req *http.Request) (*http.Response, error) {
		calls++
		if req.URL.String() != endpoint+"responses" {
			t.Fatal(req.URL)
		}
		return fakeResponse(req, 200, "text/event-stream", "data: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n"), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	saved, err := store.Load(s.ID)
	if err != nil || calls != 2 || len(saved.Messages) != 4 || saved.Messages[2].Content != "again" {
		t.Fatal(calls, saved, err)
	}
	done, err := q.Get(t.Context(), r.ID)
	if err != nil || done.Completed != 2 {
		t.Fatal(done, err)
	}
}

func TestDetachedDaemon(t *testing.T) {
	dir := t.TempDir()
	call := func(action string) (string, error) {
		out, _, err := executeTest(t, []string{"daemon", action, "--history-dir", dir, "--base-url", "https://daemon.invalid/v1/"}, "", nil)
		return strings.TrimSpace(out), err
	}
	t.Cleanup(func() { call("stop") })
	if out, err := call("start"); err != nil || out != "running" {
		t.Fatal(out, err)
	}
	if _, err := call("start"); err == nil {
		t.Fatal("second worker started")
	}
	if out, err := call("stop"); err != nil || out != "stopped" {
		t.Fatal(out, err)
	}
	if out, err := call("status"); err != nil || out != "stopped" {
		t.Fatal(out, err)
	}
}

func TestWorkerEnvironment(t *testing.T) {
	env := []string{"HOME=/home/demo", "CHATGPT_ADMIN_KEY=private", "OPENAI_ADMIN_KEY=private", "openai_admin_key=private", "OPENAI_WEBHOOK_SECRET=private", "OPENAI_API_URL=unused", "OPENAI_BASE_URL=unused", "OPENAI_API_KEY=inference", "OPENAI_PROJECT_ID=team"}
	app := application{}
	if got := app.workerEnv(env); !slices.Equal(got, []string{"HOME=/home/demo", "OPENAI_API_KEY=inference", "OPENAI_PROJECT_ID=team", "OPENAI_BASE_URL=https://api.openai.com/v1/"}) {
		t.Fatal(got)
	}
	app.plan = true
	if got := app.workerEnv(env); !slices.Equal(got, []string{"HOME=/home/demo", "OPENAI_BASE_URL=https://api.openai.com/v1/"}) {
		t.Fatal(got)
	}
}

func TestDaemonStatusJSON(t *testing.T) {
	out, _, err := executeTest(t, []string{"daemon", "status", "--history-dir", t.TempDir(), "-o", "json"}, "", nil)
	if err != nil || strings.TrimSpace(out) != `{"running":false,"queued":0,"claimed":0}` {
		t.Fatal(out, err)
	}
}
