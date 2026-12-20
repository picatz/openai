package decisions

import (
	"context"
	"errors"
	"slices"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/workflow"
)

// Batch fixes the model and questions independently of the input evidence.
type Batch struct {
	Model     string     `json:"model"`
	Questions []Question `json:"questions"`
}

// Tool snapshots a batch and returns the full validated Decisions response
// as JSON. A refusal is an answer. Model estimates never authorize a tool.
func (b Batch) Tool(client *openai.Client, opts ...option.RequestOption) (workflow.Tool, error) {
	if client == nil || strings.TrimSpace(b.Model) == "" || len(b.Questions) == 0 {
		return workflow.Tool{}, errors.New("provide a Decisions client, model and questions")
	}
	if err := validateQuestions(b.Questions); err != nil {
		return workflow.Tool{}, err
	}
	b.Questions = slices.Clone(b.Questions)
	for i, q := range b.Questions {
		b.Questions[i].Choices = slices.Clone(q.Choices)
		b.Questions[i].Levels = slices.Clone(q.Levels)
	}
	opts = slices.Clone(opts)
	return workflow.Tool{Input: workflow.Text, Output: workflow.JSON, Run: func(ctx context.Context, c workflow.Call) (string, error) {
		result, err := Create(ctx, client, Request{Model: b.Model, Questions: b.Questions, Input: c.Input}, opts...)
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if err != nil {
			return "", errors.New("Decisions request failed or returned invalid answers")
		}
		return string(result.Raw), nil
	}}, nil
}
