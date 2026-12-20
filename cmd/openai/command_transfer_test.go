//go:build !wasm

package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestTranscriptTransfer(t *testing.T) {
	dir := t.TempDir()
	run := func(input string, args ...string) (string, error) {
		out, _, err := executeTest(t, append(args, "--history-dir", dir, "--base-url", "https://example.test/v1"), input, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil })
		return strings.TrimSpace(out), err
	}
	const raw = `{"version":1,"api":"chat","model":"demo","endpoint":"https://example.test/v1/","messages":[{"role":"system","content":"brief"},{"role":"user","content":"question"},{"role":"assistant","content":"answer"}]}`
	id, err := run(raw, "sessions", "import")
	if err != nil {
		t.Fatal(err)
	}
	data, err := run("", "sessions", "export", id)
	if err != nil || strings.Contains(data, "revision") || !strings.Contains(data, "brief") {
		t.Fatal(data, err)
	}
	if out, err := run(data, "dots", "import", "copy"); err != nil || out != "copy" {
		t.Fatal(out, err)
	}
	if _, err := run(strings.Replace(data, "brief", "changed", 1), "dots", "import", "copy"); err == nil {
		t.Fatal("overwrote Dot")
	}
	if got, err := run("", "dots", "export", "copy"); err != nil || got != data {
		t.Fatal(got, err)
	}
	for _, bad := range []string{strings.Replace(data, "example.test", "other.test", 1), strings.Replace(data, "assistant", "system", 1), strings.Replace(data, `"version":`, `"responses_items":[],"version":`, 1), raw + raw} {
		if _, err := run(bad, "sessions", "import"); err == nil {
			t.Fatal(bad)
		}
	}
}
