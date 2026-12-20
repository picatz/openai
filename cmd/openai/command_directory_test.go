//go:build !wasm

package main

import (
	"net/http"
	"strings"
	"testing"
)

func TestWorkspaceDirectory(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "directory")
	for _, tc := range []struct {
		args             []string
		path, body, want string
	}{
		{[]string{"service-accounts", "list"}, "service-accounts?cursor=a%2Bb&limit=20", `{"data":[{"id":"user-test","workspace_id":"` + testWorkspace + `","name":null,"enabled":false}],"has_more":false}`, `"enabled":false`},
		{[]string{"invites", "list"}, "invites?after=a%2Bb&limit=20", `{"data":[{"id":"i","email":"a@example.org","status":"pending"}],"last_id":"i","has_more":true}`, `"next":"i"`},
		{[]string{"users", "list"}, "users?after=a%2Bb&limit=20", `{"data":[{"id":"u","role":"owner"}],"last_id":"u","has_more":true}`, `"next":"u"`},
		{[]string{"groups", "list"}, "groups?cursor=a%2Bb&limit=20", `{"data":[{"id":"g","workspace_id":"` + testWorkspace + `","name":"Team"}],"cursor":"next-page","last_id":"g","has_more":true}`, `"next":"next-page"`},
		{[]string{"groups", "members", "group_123"}, "groups/group_123/users?cursor=a%2Bb&limit=20", `{"data":[{"id":"u","status":"active","group_role":"manager"}],"has_more":false}`, `"group_role":"manager"`},
	} {
		out, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			if r.Header.Get("Authorization") != "Bearer directory" || r.Method != "GET" || r.URL.String() != "https://api.chatgpt.com/v1/manage/workspaces/"+testWorkspace+"/"+tc.path {
				t.Fatal(r.URL)
			}
			return fakeResponse(r, 200, "application/json", tc.body), nil
		}, append(tc.args, "--page", "a+b")...)
		if err != nil || !strings.Contains(out, tc.want) {
			t.Fatal(err, out)
		}
	}
	for _, bad := range []string{`{"data":[],"has_more":true}`, `{"data":[{"id":"g","workspace_id":"wrong"}],"has_more":false}`, `{"data":[],"has_more":true,"cursor":"same"}`} {
		if _, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			return fakeResponse(r, 200, "application/json", bad), nil
		}, "groups", "list", "--page", "same"); err == nil {
			t.Fatal(bad)
		}
	}
	if _, err := workspaceCall(t, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected network"); return nil, nil }, "groups", "members", "../bad"); err == nil {
		t.Fatal("accepted invalid group")
	}
}

func TestWorkspaceUsage(t *testing.T) {
	t.Setenv("CHATGPT_ADMIN_KEY", "analytics")
	for _, user := range []string{"null", `"user-x"`} {
		out, err := workspaceCall(t, func(r *http.Request) (*http.Response, error) {
			q := r.URL.Query()
			if r.Method != "GET" || r.URL.Host != "api.chatgpt.com" || r.URL.Path != "/v1/analytics/workspaces/"+testWorkspace+"/usage" || r.Header.Get("Authorization") != "Bearer analytics" || q.Get("group") != "workspace" || q.Get("page") != "a+b" || q.Get("start_time") != "1767225600" {
				t.Fatal(r.URL)
			}
			return fakeResponse(r, 200, "application/json", `{"has_more":false,"data":[{"user_id":`+user+`,"start_time":1767225600,"end_time":1767312000,"totals":{"chats":1,"messages":2},"clients":[{"client_id":"CODEX_CLI","chats":1,"messages":2}]}]}`), nil
		}, "usage", "--from", "2026-01-01", "--until", "2026-01-02", "--page", "a+b")
		if user == "null" {
			if err != nil || !strings.Contains(out, "CODEX_CLI") {
				t.Fatal(err, out)
			}
		} else if err == nil || out != "" {
			t.Fatal(err, out)
		}
	}
}
