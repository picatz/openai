//go:build !wasm

package main

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStructured(t *testing.T) {
	p := filepath.Join(t.TempDir(), "schema.json")
	if err := os.WriteFile(p, []byte(`{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}`), 0600); err != nil {
		t.Fatal(err)
	}
	good := strings.Replace(responseFixture, "hello world", `{\"id\":9007199254740993}`, 1)
	for _, body := range []string{good, responseFixture, strings.Replace(good, "completed", "incomplete", 1), strings.Replace(good, "output_text", "refusal", 1)} {
		out, _, err := executeTest(t, []string{"responses", "create", "--schema", p}, "hello", func(r *http.Request) (*http.Response, error) {
			var req struct {
				Text struct {
					Format struct {
						Strict bool
						Type   string
						Schema map[string]any
					}
				}
			}
			if json.NewDecoder(r.Body).Decode(&req) != nil || !req.Text.Format.Strict || req.Text.Format.Type != "json_schema" || req.Text.Format.Schema["type"] != "object" {
				t.Fatal(req)
			}
			return fakeResponse(r, 200, "application/json", body), nil
		})
		if body == good {
			if err != nil || out != `{"id":9007199254740993}`+"\n" {
				t.Fatal(out, err)
			}
		} else if err == nil || out != "" {
			t.Fatal(err, out)
		}
	}
}
