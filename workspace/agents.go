package workspace

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
	"unicode/utf8"
)

// Agents calls published API triggers. Only supply a transport trusted with the access token.
type Agents struct {
	token     string
	transport http.RoundTripper
}

// NewAgents accepts a Workspace Agent access token. A nil transport uses http.DefaultTransport.
func NewAgents(token string, transport http.RoundTripper) (*Agents, error) {
	token = strings.TrimSpace(token)
	if token == "" {
		return nil, errors.New("missing Workspace Agent access token")
	}
	return &Agents{token, transport}, nil
}

const agentURL = "https://api.chatgpt.com/v1/workspace_agents/"

var channelID = regexp.MustCompile("^agtch_[a-zA-Z0-9_-]+$")
var runID = regexp.MustCompile("^apirun_[a-zA-Z0-9_-]+$")

type TriggerRequest struct {
	Input           string `json:"input"`
	ConversationKey string `json:"conversation_key,omitempty"`
	IdempotencyKey  string `json:"-"`
}

func (r TriggerRequest) Validate(channel string) error {
	if !channelID.MatchString(channel) {
		return errors.New("expected an agtch_ API trigger ID")
	}
	if strings.TrimSpace(r.Input) == "" || !utf8.ValidString(r.Input) || !utf8.ValidString(r.ConversationKey) {
		return errors.New("provide a nonempty input and valid UTF-8 text")
	}
	for _, c := range r.IdempotencyKey {
		if c < 33 || c > 126 {
			return errors.New("use visible ASCII characters for the idempotency key")
		}
	}
	return nil
}

type AcceptedRun struct {
	ID              string `json:"agent_trigger_run_id"`
	ConversationURL string `json:"conversation_url"`
}

type Run struct {
	Object          string    `json:"object"`
	ID              string    `json:"id"`
	Status          string    `json:"status"`
	CreatedAt       int64     `json:"created_at"`
	AgentID         string    `json:"agent_id"`
	APITriggerID    string    `json:"api_trigger_id"`
	ConversationURL string    `json:"conversation_url"`
	Error           *RunError `json:"error"`
}
type RunError struct {
	Code string `json:"code"`
}

func conversationURL(s string) bool {
	u, err := url.Parse(s)
	return err == nil && u.Scheme == "https" && u.Host == "chatgpt.com" && u.User == nil && strings.HasPrefix(u.Path, "/c/")
}

// Trigger starts a run. Reuse an idempotency key only when retrying the same event.
func (a *Agents) Trigger(ctx context.Context, channel string, input TriggerRequest) (AcceptedRun, error) {
	if err := input.Validate(channel); err != nil {
		return AcceptedRun{}, err
	}
	data, err := json.Marshal(input)
	if err != nil {
		return AcceptedRun{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, agentURL+channel+"/trigger", bytes.NewReader(data))
	if err != nil {
		return AcceptedRun{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("OpenAI-Beta", "workspace_agent_runs=v1")
	if input.IdempotencyKey != "" {
		req.Header.Set("Idempotency-Key", input.IdempotencyKey)
	}
	var out AcceptedRun
	if err := a.request(req, http.StatusAccepted, &out); err != nil {
		return AcceptedRun{}, err
	}
	if !runID.MatchString(out.ID) || !conversationURL(out.ConversationURL) {
		return AcceptedRun{}, errInvalid
	}
	return out, nil
}

// Status reads one run. Open the conversation in ChatGPT to see the reply.
func (a *Agents) Status(ctx context.Context, channel, id string) (Run, error) {
	if !channelID.MatchString(channel) || !runID.MatchString(id) {
		return Run{}, errors.New("expected an agtch_ trigger ID and an apirun_ run ID")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, agentURL+channel+"/runs/"+id, nil)
	if err != nil {
		return Run{}, err
	}
	var out Run
	if err := a.request(req, http.StatusOK, &out); err != nil {
		return Run{}, err
	}
	if out.Object != "workspace_agent.trigger_run" || out.ID != id || out.APITriggerID != channel || out.Status == "" || out.ConversationURL != "" && !conversationURL(out.ConversationURL) {
		return Run{}, errInvalid
	}
	return out, nil
}

func (a *Agents) request(req *http.Request, expected int, out any) error {
	if a.token == "" {
		return errors.New("missing Workspace Agent access token")
	}
	req.Header.Set("Authorization", "Bearer "+a.token)
	return doJSON(req, a.transport, expected, out)
}

// Wait polls a run every five seconds until it leaves queued or in_progress.
// A suspended, failed or unknown state is returned for the caller to handle.
// The deadline limits observation only. It never cancels or retries a run.
func (a *Agents) Wait(ctx context.Context, channel, id string) (Run, error) {
	if _, ok := ctx.Deadline(); !ok {
		return Run{}, errors.New("waiting for an agent run requires a deadline")
	}
	for {
		result, err := a.Status(ctx, channel, id)
		if err != nil {
			return Run{}, err
		}
		if result.Status != "queued" && result.Status != "in_progress" {
			return result, nil
		}
		select {
		case <-ctx.Done():
			return Run{}, ctx.Err()
		case <-time.After(5 * time.Second):
		}
	}
}
