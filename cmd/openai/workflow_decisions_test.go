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

	"github.com/picatz/openai/decisions"
)

func TestWorkflowDecisions(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body decisions.Request
		if r.Method != "POST" || r.URL.Path != "/v1/decisions" || json.NewDecoder(r.Body).Decode(&body) != nil || body.Input != "Refund needed" || body.Model != "gpt-6-luna" || len(body.Questions) != 3 {
			t.Error("incorrect batch request")
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"answers":[{"type":"choice","name":"team","choice":"billing"},{"type":"predicate","name":"blocked","probability":0.2},{"type":"refusal","name":"impact"}],"extra":"preserved"}`)
	}))
	defer srv.Close()
	root := filepath.Join("..", "..", "examples", "workflow")
	source, err := os.ReadFile(filepath.Join(root, "..", "decisions", "questions.json"))
	if err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(t.TempDir(), "questions.json")
	write := func(s string) {
		if err := os.WriteFile(file, []byte(s), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write(string(source))
	invoke := func(action string, opts ...string) (string, error) {
		args := []string{"workflow", action, filepath.Join(root, "triage.json"), "--base-url", srv.URL + "/v1", "--questions", file, "-o", "json"}
		out, _, err := executeTest(t, append(args, opts...), `{"ticket":"Refund needed","private":"omit"}`, nil)
		return out, err
	}
	check, err := invoke("check")
	var review workflowReview
	if err != nil || json.Unmarshal([]byte(check), &review) != nil || review.Approval == "" || review.Decisions == nil || len(review.Decisions.Questions) != 3 || review.Endpoint != srv.URL+"/v1/" {
		t.Fatal(check, err)
	}
	if _, err := invoke("run"); err == nil || calls.Load() != 0 {
		t.Fatal("unapproved request")
	}
	if out, err := invoke("run", "--approve", review.Approval); err != nil || !strings.Contains(out, "preserved") || !strings.Contains(out, "refusal") || calls.Load() != 1 {
		t.Fatal(out, err)
	}
	write(strings.Replace(string(source), "unable", "able", 1))
	if _, err := invoke("run", "--approve", review.Approval); err == nil || calls.Load() != 1 {
		t.Fatal("accepted changed questions")
	}
	write(`{"model":"x","questions":[],"input":"other"}`)
	if _, err := invoke("check"); err == nil {
		t.Fatal("accepted user input in configuration")
	}
}
