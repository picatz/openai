package chatgpt

import (
	"net/http"
	"path/filepath"
	"sync/atomic"
	"testing"
)

func TestPlanRefreshAndScope(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "auth")
	err := update(t.Context(), dir, "work", func(r *registry) error {
		r.Accounts["work"] = account{ClientID: "issued", Subject: "test", AccessToken: "expired", RefreshToken: "rotate", Scopes: []string{"resource.invoke", "chatgpt.tokens.use.direct"}}
		return save(dir, *r)
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := Open(dir, "work")
	if err != nil {
		t.Fatal(err)
	}
	var refreshes atomic.Int32
	p.http.Transport = transport(func(r *http.Request) (*http.Response, error) {
		switch r.URL.String() {
		case tokenURL:
			refreshes.Add(1)
			if r.FormValue("refresh_token") != "rotate" || r.FormValue("resource") != resource || r.FormValue("client_id") != "issued" {
				t.Error("bad refresh")
			}
			return response(`{"refresh_token":"replacement","access_token":"renewed","token_type":"Bearer","expires_in":3600}`), nil
		case resource + "/models":
			if r.Header.Get("Authorization") != "Bearer renewed" {
				t.Error("bad credential")
			}
			return response(`{"models":[]}`), nil
		default:
			t.Error("wrong endpoint")
			return response("{}"), nil
		}
	})
	done := make(chan error, 2)
	for range 2 {
		go func() { _, err := p.Models(t.Context()); done <- err }()
	}
	for range 2 {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	r, err := read(dir)
	if err != nil || refreshes.Load() != 1 || r.Accounts["work"].RefreshToken != "replacement" {
		t.Fatal("rotation not atomic")
	}
	for _, url := range []string{resource + "/chat/completions", "https://other.invalid/v1/responses", resource + "/responses?other=1"} {
		req, _ := http.NewRequest("POST", url, nil)
		if _, err := p.Do(req); err == nil {
			t.Error("unsupported request accepted")
		}
	}

	redirects := 0
	p.http.Transport = transport(func(req *http.Request) (*http.Response, error) {
		redirects++
		resp := response("")
		resp.StatusCode = http.StatusTemporaryRedirect
		resp.Header.Set("Location", "https://other.invalid/v1/models")
		return resp, nil
	})
	if _, err := p.Models(t.Context()); err == nil || redirects != 1 {
		t.Fatalf("redirect not rejected: requests=%d err=%v", redirects, err)
	}
}
