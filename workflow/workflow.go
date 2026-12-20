// Package workflow composes bounded, sequential pipelines of host-provided tools.
// A plan is data. It cannot load code, discover tools or grant permissions.
package workflow

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"regexp"
	"unicode/utf8"
)

// Kind distinguishes wire formats. Use distinct kinds for sensitive outputs
// that must not flow directly into general-purpose tools.
type Kind string

const (
	Text          Kind = "text"
	JSON          Kind = "json"
	MaxPlanBytes       = 64 << 10
	MaxValueBytes      = 16 << 20
	MaxSteps           = 32
)

type Plan struct {
	Steps []Step `json:"steps"`
}

type Step struct {
	ID   string `json:"id"`
	Tool string `json:"tool"`
	With string `json:"with,omitzero"`
}

// Decode accepts a single bounded plan, rejecting duplicate and unknown fields.
// Compile validates the steps against the host's tools.
func Decode(r io.Reader) (Plan, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxPlanBytes+1))
	if err != nil {
		return Plan{}, err
	}
	if len(b) > MaxPlanBytes {
		return Plan{}, errors.New("workflow exceeds 64 KiB")
	}
	var p Plan
	if err := json.Unmarshal(b, &p, json.RejectUnknownMembers(true)); err != nil {
		return Plan{}, fmt.Errorf("decode workflow: %w", err)
	}
	return p, nil
}

// Call contains the exact immutable input and configuration seen by a tool.
type Call struct {
	Step
	Input string
}

// Tool is trusted Go code running with the host's privileges. Validate must be
// pure. Without Validate the tool accepts no configuration. Run must honor ctx.
type Tool struct {
	Input, Output Kind
	Validate      func(with string) error
	Run           func(context.Context, Call) (string, error)
}

type operation struct {
	step Step
	tool Tool
}

// Program is a snapshot of a checked pipeline. Concurrent runs require
// concurrency-safe tool callbacks.
type Program struct {
	ops []operation
}

var name = regexp.MustCompile(`^[a-z][a-z0-9_.-]{0,63}$`)

// Compile checks every step before execution. Only expose trusted tools here.
func Compile(p Plan, tools map[string]Tool) (*Program, error) {
	if len(p.Steps) == 0 || len(p.Steps) > MaxSteps {
		return nil, fmt.Errorf("expected 1 to %d steps", MaxSteps)
	}
	prog := &Program{}
	seen := make(map[string]bool)
	size := 0
	for i, s := range p.Steps {
		if !name.MatchString(s.ID) || seen[s.ID] || !name.MatchString(s.Tool) {
			return nil, fmt.Errorf("step %d: invalid name or duplicate ID", i+1)
		}
		seen[s.ID] = true
		size += len(s.With)
		if size > MaxPlanBytes || !utf8.ValidString(s.With) {
			return nil, fmt.Errorf("%s: invalid or oversized configuration", s.ID)
		}
		t, ok := tools[s.Tool]
		if !ok || t.Run == nil || t.Input == "" || t.Output == "" {
			return nil, fmt.Errorf("%s: unavailable tool %q", s.ID, s.Tool)
		}
		if i > 0 && prog.ops[i-1].tool.Output != t.Input {
			return nil, fmt.Errorf("%s: expected %s after %s", s.ID, t.Input, prog.ops[i-1].tool.Output)
		}
		if t.Validate != nil {
			if err := t.Validate(s.With); err != nil {
				return nil, fmt.Errorf("%s: %w", s.ID, err)
			}
		} else if s.With != "" {
			return nil, fmt.Errorf("%s: unexpected configuration", s.ID)
		}
		prog.ops = append(prog.ops, operation{s, t})
	}
	return prog, nil
}

var ErrDenied = errors.New("workflow tool denied")

// Authorize decides on each invocation before the tool runs. Inputs can be
// sensitive. Record only step IDs and decisions in general-purpose logs.
type Authorize func(context.Context, Call) bool

// Run returns only the final value. Failure stops the pipeline without retry
// or rollback. Tools and authorization callbacks receive the same call.
func (p *Program) Run(ctx context.Context, input string, allow Authorize) (string, error) {
	if allow == nil || p == nil || len(p.ops) == 0 {
		return "", ErrDenied
	}
	if !valid(p.ops[0].tool.Input, input) {
		return "", errors.New("invalid or oversized workflow input")
	}
	for _, op := range p.ops {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		c := Call{Step: op.step, Input: input}
		if !allow(ctx, c) {
			return "", fmt.Errorf("%s: %w", c.ID, ErrDenied)
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		v, err := op.tool.Run(ctx, c)
		if err != nil {
			return "", fmt.Errorf("%s: %w", c.ID, err)
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		if !valid(op.tool.Output, v) {
			return "", fmt.Errorf("%s: invalid or oversized result", c.ID)
		}
		input = v
	}
	return input, nil
}

func valid(k Kind, s string) bool {
	if len(s) > MaxValueBytes || !utf8.ValidString(s) {
		return false
	}
	if k != JSON {
		return true
	}
	return jsontext.Value(s).IsValid()
}
