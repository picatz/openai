// Package computer adapts Responses computer calls to host-provided displays.
// It has no default device, network connection or input controls.
package computer

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"image"
	"image/png"
	"sync/atomic"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
)

var (
	ErrDenied = errors.New("computer observation denied")
	ErrUsed   = errors.New("computer observation already consumed")
)

// Observation grants at most one capture of a trusted, isolated display.
// Do not copy an Observation. Treat returned pixels as sensitive.
type Observation struct {
	used    atomic.Bool
	approve func(context.Context, string) bool
	capture func(context.Context) (image.Image, error)
}

// NewObservation requires an explicit host decision before capture. The approval
// callback receives the untrusted call ID. Base authorization on trusted state,
// never the ID alone. Capture must return an immutable, already redacted frame.
func NewObservation(approve func(context.Context, string) bool, capture func(context.Context) (image.Image, error)) *Observation {
	return &Observation{approve: approve, capture: capture}
}

// Observe accepts only a completed, single screenshot request with explicitly
// empty safety checks. An approval attempt consumes the grant even on failure.
// The caller decides whether to submit the result as Responses input.
func (o *Observation) Observe(ctx context.Context, call responses.ResponseComputerToolCall) (responses.ResponseInputItemUnionParam, error) {
	var empty responses.ResponseInputItemUnionParam
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	if o.approve == nil || o.capture == nil || call.Type != "computer_call" || call.Status != "completed" || call.CallID == "" || call.PendingSafetyChecks == nil || len(call.PendingSafetyChecks) != 0 {
		return empty, ErrDenied
	}
	single := call.Action.Type == "screenshot" && call.Actions == nil
	batch := call.Action.Type == "" && !call.JSON.Action.Valid() && len(call.Actions) == 1 && call.Actions[0].Type == "screenshot"
	if !single && !batch {
		return empty, ErrDenied
	}
	if !o.used.CompareAndSwap(false, true) {
		return empty, ErrUsed
	}
	if !o.approve(ctx, call.CallID) {
		return empty, ErrDenied
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	frame, err := o.capture(ctx)
	if err != nil {
		return empty, err
	}
	if frame == nil {
		return empty, errors.New("missing display frame")
	}
	bounds := frame.Bounds()
	if bounds.Empty() || bounds.Dx() <= 0 || bounds.Dy() <= 0 || bounds.Dx() > 4096 || bounds.Dy() > 4096 || bounds.Dx()*bounds.Dy() > 4096*2160 {
		return empty, errors.New("invalid display dimensions")
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, frame); err != nil {
		return empty, err
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	data := "data:image/png;base64," + base64.StdEncoding.EncodeToString(buf.Bytes())
	return responses.ResponseInputItemParamOfComputerCallOutput(call.CallID, responses.ResponseComputerToolCallOutputScreenshotParam{ImageURL: openai.String(data)}), nil
}
