//go:build !wasm

package main

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

func TestDoctorOffline(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "secret-value")
	t.Setenv("OPENAI_ADMIN_KEY", "secret-admin")
	t.Setenv("PATH", "")
	dir := filepath.Join(t.TempDir(), "secret-path")
	for _, tc := range []struct {
		url, require string
		ok           bool
	}{
		{"https://secret-host.invalid/v1", "api-key", true},
		{"https://secret-value@secret-host.invalid", "api-key", false},
		{"http://secret-host.invalid", "endpoint", false},
		{"http://127.0.0.1:1234/v1", "endpoint", true},
		{"https://api.openai.com/v1/", "codex", false},
	} {
		out, stderr, err := executeTest(t, []string{"doctor", "-o", "json", "--require", tc.require, "--history-dir", dir, "--base-url", tc.url}, "", nil)
		var report struct {
			OK     bool
			Checks []diagnostic
		}
		if (err == nil) != tc.ok || json.Unmarshal([]byte(out), &report) != nil || report.OK != tc.ok || len(report.Checks) == 0 || strings.Contains(out+stderr, "secret") {
			t.Fatal(out, stderr, err)
		}
	}
}
