//go:build !wasm

package main

import (
	"bytes"
	"net/http"
	"strings"
	"testing"
)

func TestOrgBilling(t *testing.T) {
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	for _, tc := range []struct{ args, path, body, want string }{
		{"costs --from 2026-01-01 --until 2026-02-01 --project proj_A --group-by line_item --page abc", "costs", `{"has_more":true,"next_page":"def","data":[{"start_time":1767225600,"results":[{"object":"organization.costs.result","amount":{"value":0.01234567890123456789,"currency":"usd"},"line_item":"model\ninput"}]}]}`, "2026-01-01\t0.01234567890123456789\tusd\t\tmodel�input\n"},
		{"spend-limit", "spend_limit", `{"interval":"month","currency":"USD","threshold_amount":10005,"enforcement":{"status":"active"}}`, "USD 100.05/month\tactive\n"},
	} {
		var out, stderr bytes.Buffer
		cmd := newOrgCommand(&application{output: "text"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Host != "api.openai.com" || r.URL.Path != "/v1/organization/"+tc.path || r.Header.Get("Authorization") != "Bearer admin" {
				t.Fatal(r.URL)
			}
			q := r.URL.Query()
			if tc.path == "costs" && (q.Get("project_ids[]") != "proj_A" || q.Get("group_by[]") != "line_item" || q.Get("start_time") != "1767225600" || q.Get("end_time") != "1769904000" || q.Get("page") != "abc") {
				t.Fatal(q)
			}
			return fakeResponse(r, 200, "application/json", tc.body), nil
		}))
		cmd.SetArgs(strings.Fields(tc.args))
		cmd.SetOut(&out)
		cmd.SetErr(&stderr)
		if err := cmd.ExecuteContext(t.Context()); err != nil || out.String() != tc.want || tc.path == "costs" && !strings.Contains(stderr.String(), "def") {
			t.Fatal(out.String(), stderr.String(), err)
		}
	}
}

func TestInvalidBillingInputs(t *testing.T) {
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	for _, args := range []string{"costs", "costs --from 2026-02-29", "costs --from 2026-01-01 --until 2025-12-31", "costs --from 2026-01-01 --group-by invalid"} {
		cmd := newOrgCommand(&application{output: "json"}, roundTripFunc(func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil }))
		cmd.SetArgs(strings.Fields(args))
		cmd.SilenceErrors, cmd.SilenceUsage = true, true
		if err := cmd.ExecuteContext(t.Context()); err == nil {
			t.Fatal(args)
		}
	}
}

func TestMissingSpendLimit(t *testing.T) {
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	cmd := newOrgCommand(&application{output: "json"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return fakeResponse(r, 200, "application/json", `{"currency":"USD","interval":"month","enforcement":{"status":"active"}}`), nil
	}))
	cmd.SetArgs([]string{"spend-limit"})
	cmd.SilenceErrors, cmd.SilenceUsage = true, true
	if err := cmd.ExecuteContext(t.Context()); err == nil {
		t.Fatal("reported missing threshold as zero")
	}
}

func TestUsageAndAlerts(t *testing.T) {
	t.Setenv("OPENAI_ADMIN_KEY", "admin")
	for _, tc := range []struct{ args, path, want string }{{"spend-alerts list", "spend_alerts", "12345"}, {"spend-alerts list --project proj_x", "projects/proj_x/spend_alerts", "12345"}, {"usage --from 2026-01-01 --project proj_x", "usage/completions", "proj_x\tm\t4\t20\t3"}} {
		var out bytes.Buffer
		cmd := newOrgCommand(&application{output: "text"}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.Path != "/v1/organization/"+tc.path {
				t.Fatal(r.URL)
			}
			body := `{"data":[{"id":"alert_1","currency":"USD","threshold_amount":12345}],"has_more":false}`
			if tc.path == "usage/completions" {
				q := r.URL.Query()
				if q.Get("project_ids[]") != "proj_x" || q.Get("bucket_width") != "1d" || len(q["group_by[]"]) != 2 {
					t.Fatal(q)
				}
				body = `{"data":[{"start_time":1767225600,"results":[{"object":"organization.usage.completions.result","project_id":"proj_x","model":"m","num_model_requests":4,"input_tokens":20,"output_tokens":3}]}],"has_more":false}`
			}
			return fakeResponse(r, 200, "application/json", body), nil
		}))
		cmd.SetOut(&out)
		cmd.SetArgs(strings.Fields(tc.args))
		if err := cmd.ExecuteContext(t.Context()); err != nil || !strings.Contains(out.String(), tc.want) {
			t.Fatal(err, out.String())
		}
	}
}
