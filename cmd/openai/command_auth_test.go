//go:build !wasm

package main

import (
	"strings"
	"testing"
)

func TestAuthStatusOffline(t *testing.T) {
	home := t.TempDir()
	for _, k := range []string{"XDG_CONFIG_HOME", "HOME", "AppData"} {
		t.Setenv(k, home)
	}
	t.Setenv("PATH", home)
	t.Setenv("OPENAI_API_KEY", "synthetic-secret")
	t.Setenv("OPENAI_BASE_URL", "invalid")
	out, diag, err := executeTest(t, []string{"auth", "status", "-o", "json"}, "", nil)
	if err != nil || diag != "" || strings.TrimSpace(out) != `{"api_key_set":true,"chatgpt":[]}` {
		t.Fatalf("out=%q diag=%q err=%v", out, diag, err)
	}
	if _, _, err := executeTest(t, []string{"auth", "login", "../invalid"}, "", nil); err == nil {
		t.Fatal("invalid account name accepted")
	}
}
