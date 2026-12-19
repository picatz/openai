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
