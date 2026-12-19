package main

import (
	"strings"
	"testing"
)

func TestAuth(t *testing.T) {
	installSyntheticCodex(t)
	t.Setenv("OPENAI_BASE_URL", "invalid")
	t.Setenv("OPENAI_API_KEY", "secret-value")
	for _, tc := range []struct {
		args []string
		want string
	}{
		{[]string{"login"}, "login\n"},
		{[]string{"login", "--device-auth"}, "login --device-auth\n"},
		{[]string{"logout"}, "logout\n"},
		{[]string{"status", "-o", "json"}, "{\"api_key_set\":true,\"codex\":\"signed in\"}\n"},
	} {
		out, diag, err := executeTest(t, append([]string{"auth"}, tc.args...), "", nil)
		if err != nil || out != tc.want || diag != "" {
			t.Fatalf("%v: %q %q %v", tc.args, out, diag, err)
		}
	}
	t.Setenv("PATH", t.TempDir())
	out, _, err := executeTest(t, []string{"auth", "status"}, "", nil)
	if err != nil || !strings.Contains(out, "not installed") || strings.Contains(out, "secret-value") {
		t.Fatalf("%s %v", out, err)
	}
	if _, _, err := executeTest(t, []string{"auth", "login"}, "", nil); err == nil {
		t.Fatal("expected missing executable error")
	}
}
