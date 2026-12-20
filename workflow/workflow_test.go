package workflow_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/picatz/openai/workflow"
)

func ExampleCompile() {
	p, err := workflow.Decode(strings.NewReader(`{"steps":[{"id":"clean","tool":"trim"},{"id":"title","tool":"upper"}]}`))
	if err != nil {
		panic(err)
	}
	text := func(f func(string) string) workflow.Tool {
		return workflow.Tool{Input: workflow.Text, Output: workflow.Text, Run: func(_ context.Context, c workflow.Call) (string, error) { return f(c.Input), nil }}
	}
	prog, err := workflow.Compile(p, map[string]workflow.Tool{"trim": text(strings.TrimSpace), "upper": text(strings.ToUpper)})
	if err != nil {
		panic(err)
	}
	result, err := prog.Run(context.Background(), "  hello  ", func(_ context.Context, c workflow.Call) bool {
		return c.Tool == "trim" || c.Tool == "upper"
	})
	fmt.Println(result, err)
	// Output: HELLO <nil>
}

func TestDecode(t *testing.T) {
	for _, s := range []string{`{"steps":[],"steps":[]}`, `{"steps":[{"allow":true}]}`, `{} {}`, `{"Steps":[]}`, strings.Repeat(" ", workflow.MaxPlanBytes) + "{}"} {
		if _, err := workflow.Decode(strings.NewReader(s)); err == nil {
			t.Error("accepted invalid plan")
		}
	}
}

func TestPolicy(t *testing.T) {
	var calls []workflow.Call
	tool := workflow.Tool{Input: workflow.Text, Output: workflow.Text, Run: func(_ context.Context, c workflow.Call) (string, error) { calls = append(calls, c); return "next", nil }}
	tools := map[string]workflow.Tool{"test": tool}
	first := workflow.Step{ID: "a", Tool: "test"}
	second := workflow.Step{ID: "b", Tool: "test"}
	for _, bad := range []workflow.Step{first, {ID: "b", Tool: "absent"}, {ID: "b", Tool: "test", With: "oops"}, {ID: "b\n", Tool: "test"}} {
		if _, err := workflow.Compile(workflow.Plan{Steps: []workflow.Step{first, bad}}, tools); err == nil {
			t.Fatal(bad)
		}
	}
	plan := workflow.Plan{Steps: []workflow.Step{first, second}}
	prog, err := workflow.Compile(plan, tools)
	if err != nil {
		t.Fatal(err)
	}
	plan.Steps[0].Tool = "changed"
	delete(tools, "test")
	if _, err := prog.Run(t.Context(), "private", nil); !errors.Is(err, workflow.ErrDenied) {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	if _, err := prog.Run(ctx, "private", func(context.Context, workflow.Call) bool { cancel(); return true }); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	var seen []workflow.Call
	got, err := prog.Run(t.Context(), "private", func(_ context.Context, c workflow.Call) bool { seen = append(seen, c); return c.ID == "a" })
	if got != "" || !errors.Is(err, workflow.ErrDenied) || len(calls) != 1 || len(seen) != 2 || calls[0] != seen[0] || calls[0].Step != first || seen[1].Input != "next" {
		t.Fatal(err, calls, seen)
	}
}

func TestFormats(t *testing.T) {
	calls := 0
	tool := workflow.Tool{Input: workflow.JSON, Output: workflow.Text, Run: func(context.Context, workflow.Call) (string, error) { calls++; return "bad", nil }}
	p := workflow.Plan{Steps: []workflow.Step{{ID: "a", Tool: "x"}, {ID: "b", Tool: "x"}}}
	if _, err := workflow.Compile(p, map[string]workflow.Tool{"x": tool}); err == nil {
		t.Fatal("type mismatch")
	}
	tool.Output = workflow.JSON
	prog, err := workflow.Compile(p, map[string]workflow.Tool{"x": tool})
	if err != nil {
		t.Fatal(err)
	}
	for _, in := range []string{`{"k":1,"k":2}`, "invalid", "{}"} {
		if _, err := prog.Run(t.Context(), in, func(context.Context, workflow.Call) bool { return true }); err == nil {
			t.Fatal(in)
		}
	}
	if calls != 1 {
		t.Fatal(calls)
	}
}
