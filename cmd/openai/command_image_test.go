//go:build !wasm

package main

import (
	"encoding/json"
	"net/http"
	"reflect"
	"testing"
)

func TestImageGeneration(t *testing.T) {
	const raw = `{"data":[{"b64_json":"YQ=="}],"future_field":true}`
	for _, tc := range []struct {
		name     string
		flags    []string
		params   string
		response string
		want     string
	}{
		{"default", nil, `{"model":"gpt-image-2"}`, raw, "data:image/png;base64,YQ==\n"},
		{"custom", []string{"--model", "gpt-image-1.5", "--quality", "low", "--size", "1024x1024"}, `{"model":"gpt-image-1.5","quality":"low","size":"1024x1024"}`, `{"data":[{"b64_json":"YQ=="}],"output_format":"webp"}`, "data:image/webp;base64,YQ==\n"},
		{"legacy", []string{"--model", "dall-e-3"}, `{"model":"dall-e-3","style":"vivid","quality":"hd","size":"1792x1024"}`, `{"data":[{"url":"https://example.org/image"}]}`, "https://example.org/image\n"},
		{"json", []string{"--output", "json"}, `{"model":"gpt-image-2"}`, raw, raw + "\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OPENAI_MODEL", "text-only")
			out, _, err := executeTest(t, append([]string{"image", "a tree"}, tc.flags...), "", func(r *http.Request) (*http.Response, error) {
				var got, want map[string]any
				if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
					t.Fatal(err)
				}
				if err := json.Unmarshal([]byte(tc.params), &want); err != nil {
					t.Fatal(err)
				}
				want["prompt"] = "a tree"
				want["n"] = float64(1)
				if r.URL.Path != "/v1/images/generations" || !reflect.DeepEqual(got, want) {
					t.Fatalf("%s got %v, want %v", r.URL.Path, got, want)
				}
				return fakeResponse(r, 200, "application/json", tc.response), nil
			})
			if err != nil || out != tc.want {
				t.Fatalf("output %q, error %v", out, err)
			}
		})
	}
}

func TestImageRejectsLegacyStyle(t *testing.T) {
	_, _, err := executeTest(t, []string{"image", "a tree", "--style", "vivid"}, "", func(*http.Request) (*http.Response, error) {
		t.Fatal("unexpected network request")
		return nil, nil
	})
	if err == nil {
		t.Fatal("expected unsupported style error")
	}
}
