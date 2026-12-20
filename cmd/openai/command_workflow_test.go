//go:build !wasm

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func workflowFile(t *testing.T, steps string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "plan.json")
	if err := os.WriteFile(path, []byte(`{"steps":[`+steps+`]}`), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

const extractSteps = `{"id":"pick","tool":"json.get","with":"notes"},{"id":"read","tool":"json.string"}`

func TestWorkflowLocal(t *testing.T) {
	path := workflowFile(t, extractSteps)
	for _, input := range []string{`{"notes":null}`, `{"notes":23}`, `{}`, `{"notes":"a","notes":"b"}`} {
		if out, _, err := executeTest(t, []string{"workflow", "run", path}, input, nil); err == nil || out != "" {
			t.Fatal(input, out, err)
		}
	}
	out, trace, err := executeTest(t, []string{"workflow", "run", path, "--trace", "-o", "json"}, `{"notes":"private"}`, nil)
	if err != nil || out != "\"private\"\n" || trace != "pick\tjson.get\nread\tjson.string\n" {
		t.Fatal(err, out, trace)
	}
}

func TestWorkflowApproval(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := calls.Add(1)
		if n > 1 {
			w.Header().Set("Location", "/other")
			w.WriteHeader(http.StatusTemporaryRedirect)
			return
		}
		var b map[string]any
		if r.URL.Path != "/v1/responses" || json.NewDecoder(r.Body).Decode(&b) != nil || b["input"] != "private" || b["instructions"] != "summarize" || b["store"] != false || b["tools"] != nil {
			t.Error("unexpected request")
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, responseFixture)
	}))
	defer srv.Close()
	path := workflowFile(t, extractSteps+`,{"id":"write","tool":"respond","with":"summarize"}`)
	invoke := func(action string, extra ...string) (string, error) {
		args := []string{"workflow", action, path, "--base-url", srv.URL + "/v1", "--model", "demo"}
		out, _, err := executeTest(t, append(args, extra...), `{"notes":"private","ignored":true}`, nil)
		return out, err
	}
	check, err := invoke("check")
	var review workflowReview
	if err != nil || json.Unmarshal([]byte(check), &review) != nil || review.Approval == "" || review.Endpoint != srv.URL+"/v1/" {
		t.Fatal(check, err)
	}
	for _, args := range [][]string{nil, {"--approve", review.Approval, "--model", "different"}, {"--approve", review.Approval, "--base-url", srv.URL + "/v2"}} {
		if out, err := invoke("run", args...); err == nil || out != "" || calls.Load() != 0 {
			t.Fatal(out, err)
		}
	}
	if out, err := invoke("run", "--approve", review.Approval); err != nil || out != "hello world" || calls.Load() != 1 {
		t.Fatal(out, err, calls.Load())
	}
	if out, err := invoke("run", "--approve", review.Approval); err == nil || out != "" || calls.Load() != 2 {
		t.Fatal(out, err, calls.Load())
	}
	if err := os.WriteFile(path, []byte(strings.ReplaceAll(`{"steps":[{"id":"write","tool":"respond","with":"summarize"}]}`, "summarize", "changed")), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := invoke("run", "--approve", review.Approval); err == nil || calls.Load() != 2 {
		t.Fatal(err)
	}
}

func TestWorkflowFunction(t *testing.T) {
	const raw = `{"type":"function_call","name":"extract","arguments":"{\"notes\":\"Release Friday\"}","status":"completed","call_id":"call_a"}`
	path := workflowFile(t, extractSteps)
	out, _, err := executeTest(t, []string{"workflow", "run", path, "--function", "extract"}, raw, nil)
	var got map[string]string
	if err != nil || json.Unmarshal([]byte(out), &got) != nil || got["call_id"] != "call_a" || got["output"] != "Release Friday" {
		t.Fatal(out, err)
	}
	path = workflowFile(t, `{"id":"observe","tool":"computer.observe"}`)
	if _, _, err := executeTest(t, []string{"workflow", "check", path, "--function", "extract"}, "", nil); err == nil || !strings.Contains(err.Error(), "JSON and text") {
		t.Fatal(err)
	}
}
