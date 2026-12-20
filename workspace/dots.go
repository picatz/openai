// Package workspace provides clients for ChatGPT Dots and published Workspace Agents.
// It does not use OpenAI Platform credentials or local conversation history.
package workspace

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"unicode"
	"uuid"
)

// Admin is scoped to one workspace. Set a deadline on each request context.
type Admin struct {
	workspace string
	key       string
	transport http.RoundTripper
}

// NewAdmin requires a workspace UUID and a ChatGPT Admin key. A nil transport
// uses the default HTTP transport. Only supply a transport you trust with the key.
func NewAdmin(id, key string, transport http.RoundTripper) (*Admin, error) {
	if err := ValidateWorkspace(id); err != nil {
		return nil, err
	}
	if strings.TrimSpace(key) == "" {
		return nil, errors.New("missing ChatGPT workspace admin key")
	}
	return &Admin{id, strings.TrimSpace(key), transport}, nil
}

func ValidateWorkspace(id string) error {
	u, err := uuid.Parse(id)
	if err != nil || !strings.EqualFold(u.String(), id) || u == uuid.Nil() {
		return errors.New("expected a workspace UUID")
	}
	return nil
}

// ValidateDot accepts full API IDs and short IDs copied from the Admin Console.
func ValidateDot(id string) error {
	if id == "" || id == "." || id == ".." || strings.ContainsAny(id, "/\\%?#") || strings.IndexFunc(id, func(r rune) bool { return !unicode.IsPrint(r) || unicode.IsSpace(r) }) >= 0 {
		return errors.New("invalid Dot ID")
	}
	return nil
}

type Owner struct {
	Type string `json:"type"`
	ID   string `json:"id"`
}

type Dot struct {
	Object      string  `json:"object"`
	ID          string  `json:"id"`
	DisplayName string  `json:"display_name"`
	Owners      []Owner `json:"owners"`
	CreatedAt   int64   `json:"created_at"`
	Status      *string `json:"status"` // nil means status unavailable.
}

type DotPage struct {
	Object  string  `json:"object"`
	Data    []Dot   `json:"data"`
	HasMore bool    `json:"has_more"`
	Next    *string `json:"next"`
}

var errInvalid = errors.New("unexpected ChatGPT workspace response")

// ListDots returns one page. Continue while HasMore, even if Data is empty.
func (a *Admin) ListDots(ctx context.Context, limit int, page string) (DotPage, error) {
	if limit < 1 || limit > 25 {
		return DotPage{}, errors.New("limit must be between 1 and 25")
	}
	q := url.Values{"limit": {strconv.Itoa(limit)}}
	if page != "" {
		q.Set("page", page)
	}
	var result DotPage
	if err := a.request(ctx, http.MethodGet, "dots?"+q.Encode(), &result); err != nil {
		return DotPage{}, err
	}
	if result.Object != "page" || result.Data == nil || result.HasMore && (result.Next == nil || *result.Next == "" || *result.Next == page) {
		return DotPage{}, errInvalid
	}
	for _, d := range result.Data {
		if d.Object != "workspace.dot" || ValidateDot(d.ID) != nil {
			return DotPage{}, errInvalid
		}
	}
	return result, nil
}

func (a *Admin) GetDot(ctx context.Context, id string) (Dot, error) { return a.dot(ctx, id, "") }

// PauseDot places an administrator hold on the Dot.
func (a *Admin) PauseDot(ctx context.Context, id string) (Dot, error) { return a.dot(ctx, id, "pause") }

// ResumeDot releases the administrator hold. The owner may still have paused it.
func (a *Admin) ResumeDot(ctx context.Context, id string) (Dot, error) {
	return a.dot(ctx, id, "resume")
}

func (a *Admin) dot(ctx context.Context, id, action string) (Dot, error) {
	if err := ValidateDot(id); err != nil {
		return Dot{}, err
	}
	method, path := http.MethodGet, "/"+url.PathEscape(id)
	if action != "" {
		method = http.MethodPost
		path += "/" + action
	}
	var d Dot
	if err := a.request(ctx, method, "dots"+path, &d); err != nil {
		return Dot{}, err
	}
	if d.Object != "workspace.dot" || ValidateDot(d.ID) != nil {
		return Dot{}, errInvalid
	}
	return d, nil
}

func (a *Admin) request(ctx context.Context, method, suffix string, out any) error {
	return a.requestPath(ctx, method, "manage/workspaces/"+a.workspace+"/"+suffix, out)
}
func (a *Admin) requestPath(ctx context.Context, method, path string, out any) error {
	if a.key == "" {
		return errors.New("missing ChatGPT workspace admin key")
	}
	req, err := http.NewRequestWithContext(ctx, method, "https://api.chatgpt.com/v1/"+path, nil)
	if err != nil {
		return errors.New("invalid workspace request")
	}
	req.Header.Set("Authorization", "Bearer "+a.key)
	return doJSON(req, a.transport, http.StatusOK, out)
}

func doJSON(req *http.Request, transport http.RoundTripper, expected int, out any) error {
	ctx := req.Context()
	req.Header.Set("Accept", "application/json")
	client := http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return errors.New("ChatGPT workspace request failed")
	}
	defer resp.Body.Close()
	if resp.StatusCode != expected {
		return fmt.Errorf("ChatGPT workspace returned HTTP %d", resp.StatusCode)
	}
	const max = 2 << 20
	data, err := io.ReadAll(io.LimitReader(resp.Body, max+1))
	if err != nil || len(data) > max || json.Unmarshal(data, out) != nil {
		return errInvalid
	}
	return nil
}
