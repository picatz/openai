//go:build !wasm

package main

import (
	"bytes"
	"net/http"
	"strings"
	"testing"
)

const testWorkspace = "a799f8f7-5198-46e6-80ba-a70f85800a8a"

func workspaceCall(t *testing.T, transport roundTripFunc, args ...string) (string, error) {
	t.Helper()
	t.Setenv("CHATGPT_WORKSPACE_ID", testWorkspace)
	cmd := newWorkspaceCommand(&application{output: "json"}, transport)
	cmd.SilenceErrors = true
	cmd.SilenceUsage = true
	var out bytes.Buffer
	cmd.SetOut(&out)
	cmd.SetArgs(args)
	err := cmd.ExecuteContext(t.Context())
	return out.String(), err
}

func TestWorkspaceDots(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "workspace-key")
	t.Setenv("OPENAI_ADMIN_KEY", "platform-key")
	t.Setenv("OPENAI_API_KEY", "ordinary")
	const prefix = "/v1/manage/workspaces/" + testWorkspace + "/dots"
	for _, tc := range []struct {
		args                     []string
		method, path, body, want string
	}{
		{[]string{"list", "--page", "x+/=", "--limit", "25"}, "GET", "?limit=25&page=x%2B%2F%3D", `{"object":"page","data":[],"has_more":true,"next":"another"}`, `"next":"another"`},
		{[]string{"get", "short"}, "GET", "/short", `{"object":"workspace.dot","id":"full~short","status":null}`, `"status":null`},
		{[]string{"pause", "full~short", "--apply"}, "POST", "/full~short/pause", `{"object":"workspace.dot","id":"full~short","status":"admin_paused"}`, `"admin_paused"`},
		{[]string{"resume", "full~short", "--apply"}, "POST", "/full~short/resume", `{"object":"workspace.dot","id":"full~short","status":"paused"}`, `"paused"`},
	} {
		calls := 0
		out, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			calls++
			if r.Method != tc.method || r.URL.String() != "https://api.chatgpt.com"+prefix+tc.path || r.Header.Get("Authorization") != "Bearer workspace-key" || r.Body != nil {
				t.Fatal(r.Method, r.URL)
			}
			return fakeResponse(r, 200, "application/json", tc.body), nil
		}, append([]string{"dots"}, tc.args...)...)
		if err != nil || calls != 1 || !strings.Contains(out, tc.want) {
			t.Fatal(tc.args, err, out, calls)
		}
	}
}

func TestWorkspaceSafety(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "")
	t.Setenv("OPENAI_ADMIN_KEY", "platform")
	never := func(r *http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil }
	for _, action := range []string{"pause", "resume"} {
		out, err := workspaceCall(t, never, "dots", action, "example")
		if err != nil || !strings.Contains(out, `"preview":true`) {
			t.Fatal(out, err)
		}
	}
	if _, err := workspaceCall(t, never, "dots", "list"); err == nil {
		t.Fatal("accepted platform key")
	}
	t.Setenv("CHATGPT_ADMIN_KEY", "workspace")
	for _, args := range [][]string{{"get", "../bad"}, {"pause", "%2F", "--apply"}, {"list", "--limit", "26"}, {"list", "--workspace", "invalid"}} {
		if _, err := workspaceCall(t, never, append([]string{"dots"}, args...)...); err == nil {
			t.Fatal(args)
		}
	}
	calls := 0
	_, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
		calls++
		res := fakeResponse(r, 307, "text/plain", "private")
		res.Header.Set("Location", "https://other.invalid")
		return res, nil
	}, "dots", "pause", "id", "--apply")
	if err == nil || strings.Contains(err.Error(), "private") || calls != 1 {
		t.Fatal(err, calls)
	}
}

func TestUsageLimits(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "limits-only")
	for _, tc := range []struct{ limit, want string }{
		{`{"limit_amount":{"amount":"125.50","unit":"usd"},"limit":3137,"type":"limited"}`, `"125.50"`},
		{`{"limit":0}`, `"limit":0`},
		{`{"limit":null,"type":"unlimited"}`, `"unlimited"`},
		{`{"limit":null,"type":"limited"}`, ""},
		{`{"limit":0,"type":"unlimited"}`, ""},
		{`{"limit_amount":{"amount":"1.1","unit":"credit"},"limit":null}`, ""},
	} {
		out, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.String() != "https://api.chatgpt.com/v1/manage/workspaces/"+testWorkspace+"/usage_limits/workspace" || r.Header.Get("Authorization") != "Bearer limits-only" {
				t.Fatal(r.Method, r.URL)
			}
			return fakeResponse(r, 200, "application/json", `{"id":"`+testWorkspace+`","default_user_monthly_usage_limit":[`+tc.limit+`]}`), nil
		}, "limits")
		if tc.want == "" {
			if err == nil || out != "" {
				t.Fatal(tc.limit, out, err)
			}
		} else if err != nil || !strings.Contains(out, tc.want) {
			t.Fatal(tc.limit, out, err)
		}
	}
}
