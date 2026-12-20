package decisions

import (
	"encoding/json/v2"
	"errors"
	"io"
	"strings"
)

// Batch fixes the model and questions independently of the input evidence.
type Batch struct {
	Model     string     `json:"model"`
	Questions []Question `json:"questions"`
}

// DecodeBatch reads a bounded model and question set. The text to evaluate
// is provided separately, so a question file cannot replace stdin.
func DecodeBatch(r io.Reader) (Batch, error) {
	const limit = 64 << 10
	raw, err := io.ReadAll(io.LimitReader(r, limit+1))
	if err != nil {
		return Batch{}, err
	}
	if len(raw) > limit {
		return Batch{}, errors.New("questions exceed 64 KiB")
	}
	var b Batch
	if json.Unmarshal(raw, &b, json.RejectUnknownMembers(true)) != nil || strings.TrimSpace(b.Model) == "" || len(b.Questions) == 0 {
		return Batch{}, errors.New("expected a model and nonempty questions array")
	}
	if err := validateQuestions(b.Questions); err != nil {
		return Batch{}, err
	}
	return b, nil
}

// Request pairs the questions with a single input.
func (b Batch) Request(input string) Request {
	return Request{Model: b.Model, Questions: b.Questions, Input: input}
}
