package workflow

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
)

// Field selects one literal object member. No path expression is evaluated.
func Field() Tool {
	return Tool{Input: JSON, Output: JSON, Validate: func(key string) error {
		if key == "" {
			return errors.New("provide an object key in with")
		}
		return nil
	}, Run: func(_ context.Context, c Call) (string, error) {
		var obj map[string]jsontext.Value
		if json.Unmarshal([]byte(c.Input), &obj) != nil || obj[c.With] == nil {
			return "", errors.New("missing JSON object member")
		}
		return string(obj[c.With]), nil
	}}
}

// Unquote converts a JSON string to plain text.
func Unquote() Tool {
	return Tool{Input: JSON, Output: Text, Run: func(_ context.Context, c Call) (string, error) {
		var s *string
		if json.Unmarshal([]byte(c.Input), &s) != nil || s == nil {
			return "", errors.New("expected a JSON string")
		}
		return *s, nil
	}}
}
