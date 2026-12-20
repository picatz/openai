// Package structured requests strict JSON objects using the Responses API.
package structured

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"io"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/internal/httpguard"
)

// Schema is an object schema for the provider's Structured Outputs subset.
type Schema struct{ object map[string]any }

// ReadSchema checks the document boundary and root type. The API validates
// the supported keywords and enforces the schema during generation.
func ReadSchema(r io.Reader) (Schema, error) {
	const max = 1 << 20
	b, err := io.ReadAll(io.LimitReader(r, max+1))
	if err != nil {
		return Schema{}, err
	}
	var s Schema
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	if len(b) > max || !jsontext.Value(b).IsValid() || dec.Decode(&s.object) != nil || s.object["type"] != "object" {
		return Schema{}, errors.New("expected one JSON schema with object root, up to 1 MiB")
	}
	return s, nil
}

// Generate returns one completed object. Use a tagged struct as T to reject
// unknown fields. Check required fields and business constraints before use.
func Generate[T any](ctx context.Context, svc *responses.ResponseService, model, prompt string, s Schema) (T, error) {
	var zero T
	if svc == nil || s.object == nil || strings.TrimSpace(model) == "" || strings.TrimSpace(prompt) == "" {
		return zero, errors.New("expected a Responses service, model, prompt and schema")
	}
	format := responses.ResponseFormatTextConfigParamOfJSONSchema("result", s.object)
	format.OfJSONSchema.Strict = openai.Bool(true)
	r, err := svc.New(ctx, responses.ResponseNewParams{Model: model, Store: openai.Bool(false), Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)}, Text: responses.ResponseTextConfigParam{Format: format}}, httpguard.LimitJSONResponse(32<<20, 64<<10))
	if err != nil {
		return zero, err
	}
	return Decode[T](r)
}

var (
	// ErrNotCompleted indicates a missing or non-completed response.
	// Inspect Response.Status to distinguish pending, incomplete and failed requests.
	ErrNotCompleted = errors.New("structured response did not complete")
	// ErrRefused indicates a refusal in a completed response.
	ErrRefused = errors.New("model refused the structured request")
)

// Decode reads a single JSON object from a completed Responses API result.
// It skips reasoning items and rejects tool calls, multiple outputs and
// unknown struct fields. It does not validate a schema or check required
// fields. On error Decode returns the zero value of T.
func Decode[T any](r *responses.Response) (T, error) {
	var zero T
	if r == nil || r.Status != "completed" {
		return zero, ErrNotCompleted
	}
	var body jsontext.Value
	for _, item := range r.Output {
		if item.Type == "reasoning" {
			continue
		}
		if item.Type != "message" {
			return zero, errors.New("unexpected structured response item")
		}
		for _, part := range item.Content {
			if part.Type == "refusal" {
				return zero, ErrRefused
			}
			if part.Type != "output_text" || body != nil {
				return zero, errors.New("expected exactly one structured result")
			}
			body = jsontext.Value(part.Text)
		}
	}
	var result T
	if body.Kind() != '{' || jsonv2.Unmarshal(body, &result, jsonv2.RejectUnknownMembers(true)) != nil {
		return zero, errors.New("invalid structured response object")
	}
	return result, nil
}
