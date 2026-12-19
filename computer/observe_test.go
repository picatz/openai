package computer_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/computer"
)

func ExampleObservation() {
	ctx := context.Background()
	frame := image.NewRGBA(image.Rect(0, 0, 32, 32))
	// In this example the only display is an empty virtual canvas.
	grant := computer.NewObservation(func(context.Context, string) bool { return true }, func(context.Context) (image.Image, error) { return frame, nil })
	var call responses.ResponseComputerToolCall
	for _, action := range []string{"click", "screenshot"} {
		raw := fmt.Sprintf(`{"id":"cu_1","call_id":"call_%s","type":"computer_call","status":"completed","pending_safety_checks":[],"actions":[{"type":"%s"}]}`, action, action)
		if err := json.Unmarshal([]byte(raw), &call); err != nil {
			panic(err)
		}
		_, err := grant.Observe(ctx, call)
		fmt.Println(action, err)
	}
	// Output:
	// click computer observation denied
	// screenshot <nil>
}

func TestObservation(t *testing.T) {
	var call responses.ResponseComputerToolCall
	if err := json.Unmarshal([]byte(`{"id":"cu_1","call_id":"call_1","type":"computer_call","status":"completed","pending_safety_checks":[],"action":{"type":"screenshot"}}`), &call); err != nil {
		t.Fatal(err)
	}
	var captures atomic.Int32
	capture := func(context.Context) (image.Image, error) {
		captures.Add(1)
		return image.NewRGBA(image.Rect(0, 0, 2, 2)), nil
	}
	grant := computer.NewObservation(func(context.Context, string) bool { return true }, capture)
	for _, change := range []func(*responses.ResponseComputerToolCall){
		func(c *responses.ResponseComputerToolCall) { c.PendingSafetyChecks = nil },
		func(c *responses.ResponseComputerToolCall) {
			c.PendingSafetyChecks = append(c.PendingSafetyChecks, responses.ResponseComputerToolCallPendingSafetyCheck{})
		},
		func(c *responses.ResponseComputerToolCall) { c.Status = "incomplete" },
		func(c *responses.ResponseComputerToolCall) { c.Actions = responses.ComputerActionList{{Type: "click"}} },
		func(c *responses.ResponseComputerToolCall) { c.Action.Type = "type" },
	} {
		bad := call
		change(&bad)
		if _, err := grant.Observe(t.Context(), bad); !errors.Is(err, computer.ErrDenied) {
			t.Fatal(err)
		}
	}
	denied := computer.NewObservation(func(context.Context, string) bool { return false }, capture)
	if _, err := denied.Observe(t.Context(), call); !errors.Is(err, computer.ErrDenied) || captures.Load() != 0 {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			item, err := grant.Observe(t.Context(), call)
			if errors.Is(err, computer.ErrUsed) {
				return
			}
			if err != nil {
				t.Error(err)
				return
			}
			b, err := json.Marshal(item)
			if err != nil || !strings.Contains(string(b), `"call_id":"call_1"`) || !strings.Contains(string(b), `"type":"computer_call_output"`) || !strings.Contains(string(b), "data:image/png;base64,iVBOR") {
				t.Error(string(b), err)
			}
		})
	}
	wg.Wait()
	if captures.Load() != 1 {
		t.Fatal(captures.Load())
	}
}
