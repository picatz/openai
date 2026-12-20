package computer

import (
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"

	"github.com/openai/openai-go/v3/responses"
)

// ObserveJSON accepts a single Responses computer_call and returns the
// corresponding computer_call_output. The caller decides where to send it.
// The same one-shot grant applies across Observe and ObserveJSON.
func (o *Observation) ObserveJSON(ctx context.Context, raw []byte) (json.RawMessage, error) {
	const limit = 16 << 20
	var call responses.ResponseComputerToolCall
	if o == nil || len(raw) > limit || !jsontext.Value(raw).IsValid() || json.Unmarshal(raw, &call) != nil {
		return nil, ErrDenied
	}
	item, err := o.Observe(ctx, call)
	if err != nil {
		return nil, err
	}
	data, err := json.Marshal(item)
	if err != nil {
		return nil, err
	}
	if len(data) > limit {
		return nil, errors.New("encoded screenshot exceeds 16 MiB")
	}
	return data, nil
}
