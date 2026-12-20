package workflow_test

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/picatz/openai/workflow"
)

func TestFunction(t *testing.T) {
	p := workflow.Plan{Steps: []workflow.Step{{ID: "pick", Tool: "field", With: "note"}}}
	prog, err := workflow.Compile(p, map[string]workflow.Tool{"field": workflow.Field()})
	if err != nil {
		t.Fatal(err)
	}
	handle, err := prog.Function("extract")
	if err != nil {
		t.Fatal(err)
	}
	const raw = `{"type":"function_call","name":"extract","arguments":"{\"note\":42}","status":"completed","call_id":"call_a","caller":{"type":"direct"}}`
	calls := 0
	allow := func(context.Context, workflow.Call) bool { calls++; return true }
	for _, change := range [][2]string{{"direct", "program"}, {"completed", "incomplete"}, {"extract", "another"}, {"call_a", ""}, {"function_call", "message"}, {`"name":`, `"name":"extract","name":`}, {`"caller":`, `"async":true,"caller":`}, {`"caller":`, `"namespace":"foo","caller":`}, {`{\"note\":42}`, `[]`}, {`{\"note\":42}`, `{\"note\":42,\"note\":1}`}} {
		bad := strings.Replace(raw, change[0], change[1], 1)
		if out, err := handle(t.Context(), bad, allow); err == nil || out != "" || calls != 0 {
			t.Fatal(change, err, calls)
		}
	}
	if _, err := handle(t.Context(), raw, nil); !errors.Is(err, workflow.ErrDenied) {
		t.Fatal(err)
	}
	out, err := handle(t.Context(), raw, allow)
	var got map[string]string
	if err != nil || json.Unmarshal([]byte(out), &got) != nil || got["type"] != "function_call_output" || got["call_id"] != "call_a" || got["output"] != "42" || calls != 1 {
		t.Fatal(out, err, calls)
	}
}
