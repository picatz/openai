//go:build !wasm

package main

import (
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestLocalFiles(t *testing.T) {
	dir := t.TempDir()
	run := func(ok bool, input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		if (err == nil) != ok {
			t.Fatal(args, err)
		}
		return out
	}
	run(true, "", "dots", "create", "demo")
	id := strings.TrimSpace(run(true, run(true, "", "dots", "export", "demo"), "sessions", "import"))
	for _, record := range []struct{ kind, id string }{{"dots", "demo"}, {"sessions", id}} {
		k, id := record.kind, record.id
		const text = "private π\n"
		run(true, text, k, "files", "add", id, "a.txt")
		run(false, "replace", k, "files", "add", id, "a.txt")
		for _, bad := range []string{"\x00", "\xff", strings.Repeat("x", 1<<20+1)} {
			run(false, bad, k, "files", "add", id, "bad")
		}
		run(false, "content", k, "files", "add", id, "../bad")
		if got := run(true, "", k, "files", "list", id, "-o", "json"); strings.TrimSpace(got) != `[{"name":"a.txt","bytes":11}]` {
			t.Fatal(got)
		}
		if got := run(true, "", k, "files", "read", id, "a.txt"); got != text {
			t.Fatal("file changed")
		}
		if strings.Contains(run(true, "", k, "export", id), "private") {
			t.Fatal("export leaked file")
		}
		if k == "sessions" && strings.Contains(run(true, "", k, "show", id, "-o", "json"), "private") {
			t.Fatal("show leaked file")
		}
		flags := confirmDelete(t, run(true, "", k, "files", "delete", id, "a.txt", "-o", "json"))
		if k == "sessions" {
			flags = flags[:3]
		}
		remove := []string{k, "files", "delete", id, "a.txt"}
		run(false, "", append(remove, "--apply")...)
		run(true, "second", k, "files", "add", id, "b")
		run(false, "", append(remove, flags...)...)
		flags[2] = "3"
		run(true, "", append(remove, flags...)...)
		run(false, "", k, "files", "read", id, "a.txt")
		if run(true, "", k, "files", "read", id, "b") != "second" {
			t.Fatal("lost sibling file")
		}
	}
}

func TestDotFilesStayLocal(t *testing.T) {
	dir := t.TempDir()
	calls := 0
	run := func(input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir), input, func(r *http.Request) (*http.Response, error) {
			calls++
			b, err := io.ReadAll(r.Body)
			if err != nil || strings.Contains(string(b), "private") {
				t.Fatal("unexpected file content in request", err)
			}
			return fakeResponse(r, 200, "text/event-stream", "data: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n"), nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	run("", "dots", "create", "demo")
	run("private", "dots", "files", "add", "demo", "private.txt")
	run("", "dots", "chat", "demo", "hello")
	if run("", "dots", "files", "read", "demo", "private.txt") != "private" || calls != 1 {
		t.Fatal("lost file or unexpected request")
	}
}

func TestFileSelection(t *testing.T) {
	dir := t.TempDir()
	calls := 0
	run := func(ok bool, input string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir), input, func(r *http.Request) (*http.Response, error) {
			calls++
			b, err := io.ReadAll(r.Body)
			if err != nil || !strings.Contains(string(b), "selected-text") || !strings.Contains(string(b), "question") || strings.Contains(string(b), "unselected-text") {
				t.Fatal("wrong files in request", err)
			}
			return fakeResponse(r, 200, "text/event-stream", "data: "+`{"type":"response.completed","response":`+responseFixture+"}\n\n"), nil
		})
		if (err == nil) != ok {
			t.Fatal(args, err)
		}
		return strings.TrimSpace(out)
	}
	run(true, "", "dots", "create", "demo")
	sid := run(true, run(true, "", "dots", "export", "demo"), "sessions", "import")
	for _, target := range []struct{ group, id string }{{"dots", "demo"}, {"sessions", sid}} {
		run(true, "selected-text", target.group, "files", "add", target.id, "notes")
		run(true, "unselected-text", target.group, "files", "add", target.id, "other")
	}
	run(false, "", "responses", "create", "question", "--attach", "notes")
	run(false, "", "dots", "chat", "demo", "question", "--attach", "../notes")
	run(false, "", "dots", "chat", "demo", "question", "--attach", "notes", "--attach", "notes")
	preview := run(true, "", "dots", "run", "demo", "question", "--attach", "notes", "--dry-run", "-o", "json")
	if !strings.Contains(preview, `"attachments":["notes"]`) || strings.Contains(preview, "selected-text") || calls != 0 {
		t.Fatal("unsafe preview")
	}
	run(true, "question", "responses", "create", "-", "--session", sid, "--attach", "notes")
	run(true, "", "dots", "chat", "demo", "question", "--attach", "notes")
	run(true, "", "dots", "create", "queued")
	run(true, "selected-text", "dots", "files", "add", "queued", "notes")
	run(true, "", "dots", "run", "queued", "question", "--attach", "notes", "--queue-only")
	flags := confirmDelete(t, run(true, "", "dots", "files", "delete", "queued", "notes", "-o", "json"))
	run(true, "", append([]string{"dots", "files", "delete", "queued", "notes"}, flags...)...)
	run(true, "", "daemon", "serve", "--drain")
	if calls != 3 {
		t.Fatal(calls)
	}
}

func TestAnswerSavedFile(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		return out, err
	}
	if _, err := run("", "dots", "create", "editor"); err != nil {
		t.Fatal(err)
	}
	if _, err := run("private", "dots", "files", "add", "editor", "notes.md"); err != nil {
		t.Fatal(err)
	}
	const call = `{"type":"function_call","status":"completed","call_id":"abc","name":"read_file","arguments":"{\"name\":\"notes.md\"}"}`
	for _, input := range []string{call, strings.Replace(call, "abc", "xyz", 1), strings.Replace(call, "notes.md", "other", 1), strings.Replace(call, "read_file", "write_file", 1), strings.Replace(call, `{\"name`, `{\"more\":1,\"name`, 1)} {
		out, err := run(input, "dots", "files", "answer", "editor", "notes.md", "--call-id", "abc")
		if input == call {
			if err != nil || !strings.Contains(out, `"output":"private"`) {
				t.Fatal(out, err)
			}
		} else if err == nil || out != "" {
			t.Fatal(out, err)
		}
	}
}

func TestSnapshotCLI(t *testing.T) {
	dir := t.TempDir()
	run := func(data string, args ...string) string {
		t.Helper()
		out, _, err := executeTest(t, append(args, "--history-dir", dir), data, func(*http.Request) (*http.Response, error) { t.Fatal("network"); return nil, nil })
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	run("", "dots", "create", "editor")
	run("visible", "dots", "files", "add", "editor", "one")
	run("private", "dots", "files", "add", "editor", "two")
	out := run(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"read_file","arguments":{"name":"two"}}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"read_file","arguments":{"name":"one"}}}
`, "dots", "files", "serve", "editor", "one")
	if strings.Contains(out, "private") || !strings.Contains(out, "visible") || !strings.Contains(out, "-32602") {
		t.Fatal(out)
	}
}
