package chatgpt

import (
	"context"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/coreos/go-oidc/v3/oidc"
	"golang.org/x/oauth2"
)

const (
	issuer       = "https://auth.openai.com"
	resource     = "https://api.openai.com/v1"
	registration = "dynamic_agent_client"
	tokenURL     = issuer + "/api/accounts/oauth/token"
)

func authHTTP() *http.Client {
	return &http.Client{Timeout: 30 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}

// Login only publishes the short-lived local start link. The browser gets
// any returning account's ID token hint directly in a redirect to the issuer.
func Login(ctx context.Context, dir, name string, out io.Writer) error {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Minute)
	defer cancel()
	return login(ctx, dir, name, authHTTP(), func(link string) error {
		_, err := fmt.Fprintf(out, "Continue with ChatGPT in a browser on this computer:\n%s\n", link)
		return err
	})
}

func login(ctx context.Context, dir, name string, client *http.Client, show func(string) error) error {
	var previous account
	var host string
	if err := update(ctx, dir, name, func(r *registry) error {
		previous = r.Accounts[name]
		host = r.Host
		return nil
	}); err != nil {
		return err
	}
	listener, err := net.Listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return err
	}
	defer listener.Close()
	origin := "http://" + listener.Addr().String()
	state, nonce, verifier := rand.Text(), rand.Text(), oauth2.GenerateVerifier()
	cfg := oauth2.Config{
		ClientID: previous.ClientID, RedirectURL: origin + "/auth/callback",
		Endpoint: oauth2.Endpoint{AuthURL: issuer + "/api/accounts/authorize", TokenURL: tokenURL, AuthStyle: oauth2.AuthStyleInParams},
		Scopes:   strings.Fields("openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"),
	}
	opts := []oauth2.AuthCodeOption{oauth2.S256ChallengeOption(verifier), oidc.Nonce(nonce), oauth2.SetAuthURLParam("resource", resource), oauth2.SetAuthURLParam("ext_agent_host_id", host)}
	if cfg.ClientID == "" {
		cfg.ClientID = registration
		opts = append(opts, oauth2.SetAuthURLParam("agent_name_hint", "picatz_openai"))
	} else if previous.IDToken != "" {
		opts = append(opts, oauth2.SetAuthURLParam("id_token_hint", previous.IDToken))
	}
	authURL := cfg.AuthCodeURL(state, opts...)
	q, err := callback(ctx, listener, state, authURL, show)
	if err != nil {
		return err
	}
	if q.Has("error") || q.Get("code") == "" {
		return errors.New("ChatGPT sign-in was declined or incomplete")
	}
	id := q.Get("client_id")
	if cfg.ClientID == registration {
		if id == "" || id == registration {
			return errors.New("missing issued ChatGPT client ID")
		}
		cfg.ClientID = id
	} else if id != "" && id != cfg.ClientID {
		return errors.New("ChatGPT registration mismatch")
	}
	ctx = oidc.ClientContext(ctx, client)
	tok, err := cfg.Exchange(ctx, q.Get("code"), oauth2.VerifierOption(verifier), oauth2.SetAuthURLParam("resource", resource))
	if err != nil {
		return errors.New("ChatGPT code exchange failed; restart sign-in")
	}
	raw, _ := tok.Extra("id_token").(string)
	keys := oidc.NewRemoteKeySet(ctx, issuer+"/.well-known/jwks.json")
	verified, err := oidc.NewVerifier(issuer, keys, &oidc.Config{ClientID: cfg.ClientID}).Verify(ctx, raw)
	if err != nil || verified.Nonce != nonce || verified.Subject == "" {
		return errors.New("ChatGPT identity verification failed")
	}
	if previous.Subject != "" && previous.Subject != verified.Subject {
		return errors.New("identity changed; use a separate account name")
	}
	scope, _ := tok.Extra("scope").(string)
	a := account{ClientID: cfg.ClientID, Subject: verified.Subject, IDToken: raw, AccessToken: tok.AccessToken, RefreshToken: tok.RefreshToken, Expiry: tok.Expiry, Scopes: strings.Fields(scope)}
	if !a.allowed() || !strings.EqualFold(tok.TokenType, "Bearer") || !tok.Valid() || tok.Expiry.IsZero() || a.RefreshToken == "" {
		return errors.New("ChatGPT plan access was not granted or the token response was incomplete")
	}
	return update(ctx, dir, name, func(r *registry) error {
		current := r.Accounts[name]
		if r.Host != host || current.ClientID != previous.ClientID || current.IDToken != previous.IDToken {
			return errors.New("account changed during sign-in; retry")
		}
		for label, other := range r.Accounts {
			if label != name && other.ClientID == a.ClientID {
				return errors.New("registration already saved under a different name")
			}
		}
		r.Accounts[name] = a
		return save(dir, *r)
	})
}

func callback(ctx context.Context, l net.Listener, state, authURL string, show func(string) error) (url.Values, error) {
	host := l.Addr().String()
	start := "/start/" + rand.Text()
	result := make(chan url.Values, 1)
	srv := &http.Server{ReadHeaderTimeout: 5 * time.Second, WriteTimeout: 5 * time.Second, MaxHeaderBytes: 32 << 10}
	srv.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Referrer-Policy", "no-referrer")
		if r.Method != http.MethodGet || r.Host != host {
			http.NotFound(w, r)
			return
		}
		if r.URL.Path == start {
			w.Header().Set("Location", authURL)
			w.WriteHeader(http.StatusFound)
			return
		}
		if r.URL.Path != "/auth/callback" {
			http.NotFound(w, r)
			return
		}
		q, err := url.ParseQuery(r.URL.RawQuery)
		if err != nil || len(q["state"]) != 1 || q.Get("state") != state || len(q["client_id"]) > 1 || len(q["code"]) > 1 || q.Has("iss") && q.Get("iss") != issuer {
			http.Error(w, "Invalid sign-in callback", http.StatusBadRequest)
			return
		}
		select {
		case result <- q:
			fmt.Fprintln(w, "Return to the terminal to check sign-in.")
		default:
			http.Error(w, "Already received", http.StatusConflict)
		}
	})
	done := make(chan error, 1)
	go func() { done <- srv.Serve(l) }()
	defer srv.Close()
	if err := show("http://" + host + start); err != nil {
		return nil, err
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case err := <-done:
		return nil, err
	case q := <-result:
		stop, cancel := context.WithTimeout(ctx, time.Second)
		defer cancel()
		srv.Shutdown(stop)
		return q, nil
	}
}
