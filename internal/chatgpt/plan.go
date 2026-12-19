package chatgpt

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

// Plan is bound to one verified registration for its lifetime. It never
// returns credentials to the CLI or reads SDK environment defaults.
type Plan struct {
	dir, name, clientID, subject string
	http                         *http.Client
}

func Open(dir, name string) (*Plan, error) {
	r, err := read(dir)
	if err != nil {
		return nil, err
	}
	a, ok := r.Accounts[name]
	if !ok || !validName.MatchString(name) || a.ClientID == "" || a.Subject == "" || !a.allowed() || a.AccessToken == "" {
		return nil, errors.New("no signed-in ChatGPT plan for this account; check openai auth status or run openai auth login [name]")
	}
	return &Plan{dir: dir, name: name, clientID: a.ClientID, subject: a.Subject, http: &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}, nil
}

// HistoryID separates saved transcripts across accounts and API billing modes.
func (p *Plan) HistoryID() string {
	return fmt.Sprintf("%x", sha256.Sum256([]byte(p.clientID+"\x00"+p.subject)))
}

func (p *Plan) Do(r *http.Request) (*http.Response, error) {
	target := r.URL.String()
	inference := r.Method == http.MethodPost && target == resource+"/responses"
	catalog := r.Method == http.MethodGet && target == resource+"/models"
	if (!inference && !catalog) || (r.Host != "" && r.Host != "api.openai.com") {
		return nil, errors.New("ChatGPT access is limited to OpenAI Responses and model discovery")
	}
	var token string
	err := update(r.Context(), p.dir, p.name, func(reg *registry) error {
		a := reg.Accounts[p.name]
		if a.ClientID != p.clientID || a.Subject != p.subject || !a.allowed() || a.AccessToken == "" {
			return errors.New("ChatGPT login changed; reopen the conversation")
		}
		if time.Until(a.Expiry) < time.Minute {
			if err := p.refresh(r.Context(), &a); err != nil {
				return err
			}
			reg.Accounts[p.name] = a
			if err := save(p.dir, *reg); err != nil {
				return err
			}
			if !a.allowed() {
				return errors.New("ChatGPT plan access is no longer authorized")
			}
		}
		token = a.AccessToken
		return nil
	})
	if err != nil {
		return nil, err
	}
	req := r.Clone(r.Context())
	req.Header.Set("Authorization", "Bearer "+token)
	return p.http.Do(req)
}

func (p *Plan) refresh(ctx context.Context, a *account) error {
	if a.RefreshToken == "" {
		return errors.New("run openai auth login again to renew ChatGPT access")
	}
	form := url.Values{"grant_type": {"refresh_token"}, "refresh_token": {a.RefreshToken}, "client_id": {a.ClientID}, "resource": {resource}}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	resp, err := p.http.Do(req)
	if err != nil {
		return errors.New("could not reach ChatGPT to refresh access")
	}
	defer resp.Body.Close()
	var result struct {
		Access  string  `json:"access_token"`
		Refresh string  `json:"refresh_token"`
		Type    string  `json:"token_type"`
		Expires int64   `json:"expires_in"`
		Scope   *string `json:"scope"`
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&result) != nil || result.Access == "" || result.Refresh == "" || !strings.EqualFold(result.Type, "Bearer") || result.Expires <= 0 || result.Expires > 86400 {
		return errors.New("ChatGPT renewal failed; retry or run openai auth login again")
	}
	a.AccessToken = result.Access
	a.RefreshToken = result.Refresh
	a.Expiry = time.Now().Add(time.Duration(result.Expires) * time.Second)
	if result.Scope != nil {
		a.Scopes = strings.Fields(*result.Scope)
	}
	return nil
}

type Model struct {
	Slug string `json:"slug"`
	Name string `json:"display_name"`
}

func (p *Plan) Models(ctx context.Context) ([]Model, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, resource+"/models", nil)
	if err != nil {
		return nil, err
	}
	resp, err := p.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var catalog struct {
		Models []struct {
			Model
			Visibility string `json:"visibility"`
		} `json:"models"`
	}
	if resp.StatusCode != 200 || json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&catalog) != nil || catalog.Models == nil {
		return nil, fmt.Errorf("cannot read ChatGPT model catalog (HTTP %d)", resp.StatusCode)
	}
	models := []Model{}
	for _, m := range catalog.Models {
		if m.Visibility == "list" && m.Slug != "" {
			models = append(models, m.Model)
		}
	}
	return models, nil
}
