package computer

import (
	"context"
	"github.com/picatz/openai/workflow"
)

// Screenshot is a sensitive computer_call_output. It deliberately cannot
// flow into ordinary JSON or text tools without a host-provided adapter.
const Screenshot workflow.Kind = "computer.screenshot"

// Tool binds a single observation grant to a workflow tool. The grant is
// shared across runs. Create a fresh Observation for each new approval.
func (o *Observation) Tool() workflow.Tool {
	return workflow.Tool{Input: workflow.JSON, Output: Screenshot, Run: func(ctx context.Context, c workflow.Call) (string, error) {
		data, err := o.ObserveJSON(ctx, []byte(c.Input))
		return string(data), err
	}}
}
