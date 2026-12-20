package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestModelDiscovery(t *testing.T) {
	const model = `{"id":"local","owned_by":"name\u001b[31m","shutdown_date":"2027-03-01","custom":true}`
	for _, args := range [][]string{{"models", "list"}, {"models", "get", "local"}} {
		for _, format := range []string{"text", "json"} {
			out, _, err := executeTest(t, append(args, "--base-url", "https://local.invalid/api", "-o", format), "", func(r *http.Request) (*http.Response, error) {
				path := "/api/models"
				body := `{"object":"list","data":[` + model + `]}`
				if args[1] == "get" {
					path += "/local"
					body = model
				}
				if r.Method != "GET" || r.URL.Host != "local.invalid" || r.URL.Path != path {
					t.Fatal(r.URL)
				}
				return fakeResponse(r, 200, "application/json", body), nil
			})
			if err != nil || strings.Contains(out, "\x1b") || !strings.Contains(out, "2027-03-01") || strings.Contains(out, "custom") != (format == "json") {
				t.Fatal(out, err)
			}
		}
	}
}

func TestModelDeadline(t *testing.T) {
	t.Setenv("OPENAI_MODEL", "demo")
	for _, tc := range []struct {
		field, status string
		ok            bool
	}{
		{`,"shutdown_date":null`, "unannounced", true},
		{`,"shutdown_date":"2027-03-02"`, "shutdown_after_deadline", true},
		{`,"shutdown_date":"2027-03-01"`, "shutdown_by_deadline", false},
		{`,"shutdown_date":"2026-03-01"`, "shutdown_by_deadline", false},
		{"", "unknown", false},
		{`,"shutdown_date":"invalid"`, "", false},
	} {
		out, _, err := executeTest(t, []string{"models", "check", "--through", "2027-03-01", "-o", "json"}, "", func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Path != "/v1/models/demo" {
				t.Fatal(r.URL)
			}
			return fakeResponse(r, 200, "application/json", `{"id":"demo"`+tc.field+"}"), nil
		})
		if (err == nil) != tc.ok || !strings.Contains(out, tc.status) {
			t.Fatal(tc, out, err)
		}
	}
	if _, _, err := executeTest(t, []string{"models", "check", "--through", "2027-02-29"}, "", func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil }); err == nil {
		t.Fatal("accepted invalid date")
	}
}
