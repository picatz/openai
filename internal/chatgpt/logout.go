package chatgpt

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"strings"
	"time"
)

func Logout(ctx context.Context, dir, name string) error {
	return logout(ctx, dir, name, authHTTP())
}

func logout(ctx context.Context, dir, name string, client *http.Client) error {
	return update(ctx, dir, name, func(r *registry) error {
		a, ok := r.Accounts[name]
		if !ok {
			return errors.New("unknown ChatGPT account")
		}
		revoked := a.RefreshToken == ""
		for attempt := 0; !revoked && attempt < 2; attempt++ {
			if ctx.Err() != nil {
				break
			}
			if attempt > 0 {
				select {
				case <-ctx.Done():
				case <-time.After(500 * time.Millisecond):
				}
			}
			form := url.Values{"client_id": {a.ClientID}, "token": {a.RefreshToken}, "token_type_hint": {"refresh_token"}}
			req, _ := http.NewRequestWithContext(ctx, http.MethodPost, issuer+"/api/accounts/oauth/revoke", strings.NewReader(form.Encode()))
			req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
			resp, err := client.Do(req)
			if err != nil {
				continue
			}
			resp.Body.Close()
			revoked = resp.StatusCode == 200
			if resp.StatusCode < 500 {
				break
			}
		}
		r.Accounts[name] = account{ClientID: a.ClientID, Subject: a.Subject}
		if err := save(dir, *r); err != nil {
			return err
		}
		if !revoked {
			return errors.New("signed out locally but revocation was not confirmed; disconnect the app in ChatGPT settings")
		}
		return nil
	})
}
