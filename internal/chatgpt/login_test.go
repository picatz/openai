package chatgpt

import (
	"context"
	"crypto/rand"
	"crypto/rsa"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/go-jose/go-jose/v4"
	"golang.org/x/oauth2"
)

type transport func(*http.Request) (*http.Response, error)

func (f transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func response(body string) *http.Response {
	return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"application/json"}}, Body: io.NopCloser(strings.NewReader(body))}
}

func TestLogin(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "auth")
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	key, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	signer, err := jose.NewSigner(jose.SigningKey{Algorithm: jose.RS256, Key: key}, nil)
	if err != nil {
		t.Fatal(err)
	}
	keys, _ := json.Marshal(jose.JSONWebKeySet{Keys: []jose.JSONWebKey{{Key: key.Public()}}})
	var q url.Values
	var host string
	subject := "test-user"
	client := authHTTP()
	client.Transport = transport(func(r *http.Request) (*http.Response, error) {
		switch r.URL.String() {
		case issuer + "/.well-known/jwks.json":
			return response(string(keys)), nil
		case issuer + "/api/accounts/oauth/revoke":
			if r.FormValue("token") != "rotate" || r.FormValue("client_id") != "issued" {
				t.Error("bad revocation")
			}
			return response(""), nil
		case tokenURL:
			if r.FormValue("code") != "example" || r.FormValue("client_id") != "issued" || r.FormValue("redirect_uri") != q.Get("redirect_uri") || r.FormValue("resource") != resource || oauth2.S256ChallengeFromVerifier(r.FormValue("code_verifier")) != q.Get("code_challenge") {
				t.Error("bad code exchange")
			}
			payload, _ := json.Marshal(map[string]any{"iss": issuer, "aud": "issued", "nonce": q.Get("nonce"), "exp": time.Now().Add(time.Hour).Unix(), "sub": subject})
			signed, err := signer.Sign(payload)
			if err != nil {
				return nil, err
			}
			raw, err := signed.CompactSerialize()
			if err != nil {
				return nil, err
			}
			return response(fmt.Sprintf(`{"id_token":%q,"scope":"chatgpt.tokens.use.direct resource.invoke","token_type":"Bearer","expires_in":3600,"access_token":"private","refresh_token":"rotate"}`, raw)), nil
		}
		return nil, fmt.Errorf("unexpected request")
	})
	show := func(link string) error {
		browser := authHTTP()
		res, err := browser.Get(link)
		if err != nil {
			return err
		}
		res.Body.Close()
		loc, err := res.Location()
		if err != nil {
			return err
		}
		q = loc.Query()
		if loc.Host != "auth.openai.com" || q.Get("nonce") == "" || q.Get("state") == "" || q.Get("code_challenge_method") != "S256" {
			t.Fatal("invalid authorization request")
		}
		if host == "" {
			host = q.Get("ext_agent_host_id")
			if host == "" || q.Get("client_id") != registration || q.Get("agent_name_hint") == "" {
				t.Fatal("missing registration")
			}
		} else if q.Get("client_id") != "issued" || host != q.Get("ext_agent_host_id") || q.Has("agent_name_hint") {
			t.Fatal("bad returning account")
		}
		callback := q.Get("redirect_uri") + "?code=example&client_id=issued&state="
		for _, state := range []string{"wrong", q.Get("state")} {
			resp, err := browser.Get(callback + state)
			if err != nil {
				return err
			}
			resp.Body.Close()
			if (resp.StatusCode == 200) != (state != "wrong") {
				t.Fatal("callback accepted wrong state or rejected correct state")
			}
		}
		return nil
	}
	if err := login(ctx, dir, "work", client, show); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "accounts.json")
	info, err := os.Stat(path)
	if err != nil || runtime.GOOS != "windows" && info.Mode().Perm() != 0600 {
		t.Fatal("credential permissions")
	}
	subject = "other"
	if err := login(ctx, dir, "work", client, show); err == nil {
		t.Fatal("accepted identity change")
	}
	rows, err := List(dir)
	if err != nil || len(rows) != 1 || !rows[0].PlanAccess {
		t.Fatal("lost previous account")
	}
	if err := logout(ctx, dir, "work", client); err != nil {
		t.Fatal(err)
	}
	r, err := read(dir)
	a := r.Accounts["work"]
	if err != nil || a.ClientID != "issued" || a.Subject != "test-user" || a.IDToken != "" || a.RefreshToken != "" || a.AccessToken != "" {
		t.Fatal("incorrect state after sign out")
	}
}
