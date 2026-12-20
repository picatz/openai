package workflow

import (
	"context"
	"encoding/json/v2"
	"errors"
	"regexp"
	"strings"
)

var functionName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)
var callID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,256}$`)

type functionCall struct {
	Type      string `json:"type"`
	ID        string `json:"id"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Status    string `json:"status"`
	Namespace string `json:"namespace"`
	Async     bool   `json:"async"`
	Caller    *struct {
		Type string `json:"type"`
	} `json:"caller"`
}

// Handler processes one input with the supplied invocation policy.
type Handler func(context.Context, string, Authorize) (string, error)

// Function binds a specific host-selected name to this program. The returned
// handler accepts one completed direct Responses function_call and returns a
// function_call_output item. The host controls submission, budgets and replay.
// Neither a function name nor a call ID is evidence of authorization.
func (p *Program) Function(name string) (Handler, error) {
	if !functionName.MatchString(name) {
		return nil, errors.New("invalid function name")
	}
	if p == nil || len(p.ops) == 0 || p.ops[0].tool.Input != JSON {
		return nil, errors.New("a function must accept JSON arguments")
	}
	for _, op := range p.ops {
		if op.tool.Output != JSON && op.tool.Output != Text {
			return nil, errors.New("functions support only JSON and text workflow values")
		}
	}
	return func(ctx context.Context, raw string, allow Authorize) (string, error) {
		var c functionCall
		if len(raw) > MaxValueBytes || json.Unmarshal([]byte(raw), &c, json.RejectUnknownMembers(true)) != nil ||
			c.Type != "function_call" || c.Status != "completed" || c.Name != name || !callID.MatchString(c.CallID) ||
			c.Namespace != "" || c.Async || c.Caller != nil && c.Caller.Type != "direct" ||
			!strings.HasPrefix(strings.TrimLeft(c.Arguments, " \t\n\r"), "{") {
			return "", ErrDenied
		}
		output, err := p.Run(ctx, c.Arguments, allow)
		if err != nil {
			return "", err
		}
		b, err := json.Marshal(map[string]string{"type": "function_call_output", "call_id": c.CallID, "output": output})
		if err != nil {
			return "", err
		}
		if len(b) > MaxValueBytes {
			return "", errors.New("function result exceeds 16 MiB")
		}
		return string(b), nil
	}, nil
}
