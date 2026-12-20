//go:build !wasm

package main

import (
	"crypto/sha256"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestComputerObserve(t *testing.T) {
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
	b, err := os.ReadFile(frame)
	if err != nil {
		t.Fatal(err)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256(b))
	const call = `{"id":"cu_1","call_id":"call_1","type":"computer_call","status":"completed","pending_safety_checks":[],"actions":[{"type":"screenshot"}]}`
	run := func(input, approval string) (string, error) {
		out, _, err := executeTest(t, []string{"computer", "observe", "--frame", frame, "--sha256", approval, "-o", "json"}, input, nil)
		return out, err
	}
	if out, err := run(call, ""); err == nil || out != "" {
		t.Fatal("missing approval")
	}
	for _, bad := range []string{strings.Replace(call, "screenshot", "click", 1), strings.Replace(call, "[]", "[{}]", 1), strings.Replace(call, "[]", "null", 1), strings.Replace(call, "completed", "in_progress", 1)} {
		if out, err := run(bad, digest); err == nil || out != "" {
			t.Fatal("accepted unsafe request", bad)
		}
	}
	out, err := run(call, digest)
	if err != nil || !strings.Contains(out, `"call_id":"call_1"`) || !strings.Contains(out, "data:image/png;base64,") {
		t.Fatal("missing screenshot", err)
	}
	write(3)
	if out, err := run(call, digest); err == nil || out != "" {
		t.Fatal("accepted changed frame")
	}
}
