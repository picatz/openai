package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestToolsOffline(t *testing.T) {
	offline := func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil }
	const call = `{"type":"function_call","status":"completed","call_id":"call_1","name":"extract","arguments":"{\"note\":\"Friday\"}"}`
	out, _, err := executeTest(t, []string{"tools", "arguments", "extract"}, call, offline)
	if err != nil || strings.TrimSpace(out) != `{"note":"Friday"}` {
		t.Fatal(out, err)
	}
	if out, _, err := executeTest(t, []string{"tools", "arguments", "other"}, call, offline); err == nil || out != "" {
		t.Fatal(out, err)
	}
	for _, id := range []string{"call_1", "call_2", ""} {
		out, _, err := executeTest(t, []string{"tools", "arguments", "extract", "--call-id", id}, call, offline)
		if id == "call_1" {
			if err != nil || out == "" {
				t.Fatal(out, err)
			}
		} else if err == nil || out != "" {
			t.Fatal(out, err)
		}
	}
	out, _, err = executeTest(t, []string{"tools", "output", "call_1"}, "Friday\n", offline)
	var v map[string]string
	if err != nil || json.Unmarshal([]byte(out), &v) != nil || v["output"] != "Friday\n" || v["call_id"] != "call_1" {
		t.Fatal(out, err)
	}
}
