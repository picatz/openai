package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestGroupedHelp(t *testing.T) {
	out, _, err := executeTest(t, []string{"--help"}, "", func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
	if err != nil {
		t.Fatal(err)
	}
	for _, part := range []string{"github.com/picatz/openai", "Chat and generation", "API resources", "Setup and help", "openai -- ", "responses create"} {
		if !strings.Contains(out, part) {
			t.Fatalf("missing %q in %s", part, out)
		}
	}
	for _, cmd := range newRootCommand().Commands() {
		if cmd.IsAvailableCommand() && cmd.GroupID == "" {
			t.Errorf("ungrouped %s", cmd.Name())
		}
	}
}
