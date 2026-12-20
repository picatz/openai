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
