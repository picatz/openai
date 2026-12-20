//go:build !wasm

package main

import (
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWorkflowObservation(t *testing.T) {
	path := workflowFile(t, `{"id":"observe","tool":"computer.observe"}`)
	frame := filepath.Join(t.TempDir(), "snapshot.png")
	write := func(size int) {
		t.Helper()
		f, err := os.Create(frame)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err := png.Encode(f, image.NewRGBA(image.Rect(0, 0, size, size))); err != nil {
			t.Fatal(err)
		}
	}
	write(2)
	check, _, err := executeTest(t, []string{"workflow", "check", path, "--frame", frame}, "", nil)
	var review workflowReview
	if err != nil || json.Unmarshal([]byte(check), &review) != nil || review.Frame == "" || review.Approval == "" {
		t.Fatal(check, err)
	}
	const call = `{"id":"cu_1","call_id":"call_1","type":"computer_call","status":"completed","pending_safety_checks":[],"actions":[{"type":"screenshot"}]}`
	run := func(input, approval string) (string, error) {
		out, _, err := executeTest(t, []string{"workflow", "run", path, "--frame", frame, "--approve", approval, "-o", "json"}, input, nil)
		return out, err
	}
	if out, err := run(call, ""); err == nil || out != "" {
		t.Fatal("missing approval")
	}
	for _, bad := range []string{strings.Replace(call, "screenshot", "click", 1), strings.Replace(call, "[]", "[{}]", 1), strings.Replace(call, "[]", "null", 1), strings.Replace(call, "completed", "in_progress", 1)} {
		if out, err := run(bad, review.Approval); err == nil || out != "" {
			t.Fatal("accepted unsafe request", bad)
		}
	}
	out, err := run(call, review.Approval)
	if err != nil || !strings.Contains(out, `"call_id":"call_1"`) || !strings.Contains(out, "data:image/png;base64,") {
		t.Fatal("missing screenshot", err)
	}
	write(3)
	if out, err := run(call, review.Approval); err == nil || out != "" {
		t.Fatal("accepted changed frame")
	}
	flow := workflowFile(t, `{"id":"observe","tool":"computer.observe"},{"id":"send","tool":"respond","with":"describe"}`)
	if _, _, err := executeTest(t, []string{"workflow", "check", flow, "--frame", frame}, "", nil); err == nil {
		t.Fatal("accepted screenshot egress")
	}
}
