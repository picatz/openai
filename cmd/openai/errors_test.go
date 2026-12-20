package main

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3"
)

func TestJSONErrors(t *testing.T) {
	for _, args := range [][]string{{"--json-errors", "fiels", "secret"}, {"--json-errors", "--invalid=secret"}} {
		var out, stderr bytes.Buffer
		code := run(t.Context(), args, strings.NewReader(""), &out, &stderr)
		if code != 2 || out.Len() != 0 || stderr.String() != `{"error":"usage","exit":2}`+"\n" {
			t.Fatal(code, out.String(), stderr.String())
		}
	}
	for _, tc := range []struct {
		err  error
		code int
	}{{context.Canceled, 130}, {context.DeadlineExceeded, 124}, {&openai.Error{StatusCode: 429}, 5}, {&openai.Error{StatusCode: 401}, 3}, {&openai.Error{StatusCode: 403}, 4}, {&openai.Error{StatusCode: 500}, 6}} {
		if _, code := errorCategory(fmt.Errorf("wrapped: %w", tc.err)); code != tc.code {
			t.Fatal(code)
		}
	}
}
