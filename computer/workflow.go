package computer

import (
	"context"
	"encoding/json"
	"encoding/json/jsontext"

	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/workflow"
)

// Screenshot is a sensitive computer_call_output. It deliberately cannot
// flow into ordinary JSON or text tools without a host-provided adapter.
const Screenshot workflow.Kind = "computer.screenshot"

// Tool binds a single observation grant to a workflow tool. The grant is
// shared across runs. Create a fresh Observation for each new approval.
func (o *Observation) Tool() workflow.Tool {
	return workflow.Tool{Input: workflow.JSON, Output: Screenshot, Run: func(ctx context.Context, c workflow.Call) (string, error) {
		b := []byte(c.Input)
		var call responses.ResponseComputerToolCall
		if o == nil || !jsontext.Value(b).IsValid() || json.Unmarshal(b, &call) != nil {
			return "", ErrDenied
		}
		item, err := o.Observe(ctx, call)
		if err != nil {
			return "", err
		}
		data, err := json.Marshal(item)
		if err != nil {
			return "", err
		}
		return string(data), nil
	}}
}
