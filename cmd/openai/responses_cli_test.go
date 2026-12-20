package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3/option"
)

const responseFixture = `{"id":"resp_test","object":"response","status":"completed","model":"test-model","output":[{"type":"message","id":"msg_test","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello world","annotations":[]}]}],"usage":{"input_tokens":2,"output_tokens":3,"total_tokens":5},"future_field":"preserved"}`

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func fakeResponse(r *http.Request, status int, contentType, body string) *http.Response {
	return &http.Response{StatusCode: status, Header: http.Header{"Content-Type": []string{contentType}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}
}
func executeTest(t *testing.T, args []string, input string, transport roundTripFunc) (string, string, error) {
	t.Helper()
	cmd := newRootCommand(option.WithAPIKey("synthetic-key"), option.WithHTTPClient(&http.Client{Transport: transport}), option.WithMaxRetries(0))
	var out, errOut bytes.Buffer
	cmd.SetArgs(args)
	cmd.SetIn(strings.NewReader(input))
	cmd.SetOut(&out)
	cmd.SetErr(&errOut)
	err := cmd.ExecuteContext(t.Context())
	return out.String(), errOut.String(), err
}

func TestCreateResponseCommands(t *testing.T) {
	for _, tc := range []struct {
		name          string
		args          []string
		input, prompt string
	}{
		{"root argument", []string{"--", "hello", "there"}, "unused", "hello there"},
		{"root pipe", nil, "piped\ninput", "piped\ninput"},
		{"responses argument", []string{"responses", "--", "hello"}, "", "hello"},
		{"create pipe", []string{"responses", "create"}, "input", "input"},
		{"stdin sentinel", []string{"responses", "create", "-"}, "input", "input"},
		{"chat pipe", []string{"responses", "chat"}, "input", "input"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			out, errOut, err := executeTest(t, tc.args, tc.input, func(r *http.Request) (*http.Response, error) {
				calls++
				if r.Method != "POST" || r.URL.Path != "/v1/responses" {
					t.Errorf("request = %s %s", r.Method, r.URL)
				}
				var body map[string]any
				if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
					t.Fatal(err)
				}
				if body["input"] != tc.prompt || body["store"] != false {
					t.Errorf("body = %v", body)
				}
				if _, ok := body["tools"]; ok {
					t.Error("unexpected paid web search tool")
				}
				return fakeResponse(r, 200, "application/json", responseFixture), nil
			})
			if err != nil || out != "hello world\n" || errOut != "" || calls != 1 {
				t.Fatalf("out=%q stderr=%q calls=%d err=%v", out, errOut, calls, err)
			}
		})
	}
}

func TestResponseGetRetrieves(t *testing.T) {
	out, _, err := executeTest(t, []string{"responses", "get", "resp_test", "--output", "json"}, "", func(r *http.Request) (*http.Response, error) {
		if r.Method != "GET" || r.URL.Path != "/v1/responses/resp_test" {
			t.Errorf("request = %s %s", r.Method, r.URL)
		}
		return fakeResponse(r, 200, "application/json", responseFixture), nil
	})
	if err != nil || !json.Valid([]byte(out)) || !strings.Contains(out, `"future_field":"preserved"`) {
		t.Fatalf("out=%q err=%v", out, err)
	}
}

func TestInvalidInputNeverRequests(t *testing.T) {
	for _, args := range [][]string{
		{}, {"fiels", "list"}, {"responses", "waIt", "resp_example"}, {"bad", "--", "private"}, {"responses", "get"}, {"responses", "get", "a", "b"}, {"responses", "delete"},
		{"--output", "yaml", "hello"}, {"--timeout", "-1s", "hello"}, {"--base-url", "file:///tmp", "hello"},
		{"--base-url", "https://user:pass@example.com/v1", "hello"}, {"--model", "", "hello"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			out, _, err := executeTest(t, args, " \n", func(r *http.Request) (*http.Response, error) {
				t.Fatal("unexpected request")
				return nil, errors.New("unexpected")
			})
			if err == nil || out != "" {
				t.Fatalf("out=%q err=%v", out, err)
			}
		})
	}
}

func TestAPIErrorPropagates(t *testing.T) {
	out, _, err := executeTest(t, []string{"responses", "chat"}, "hello", func(r *http.Request) (*http.Response, error) {
		return fakeResponse(r, 429, "application/json", `{"error":{"message":"synthetic rate limit","type":"rate_limit_error"}}`), nil
	})
	if err == nil || !strings.Contains(err.Error(), "429") || out != "" {
		t.Fatalf("out=%q err=%v", out, err)
	}
}

func TestConfigurationPrecedence(t *testing.T) {
	t.Setenv("OPENAI_API_URL", "https://legacy.invalid/api/")
	t.Setenv("OPENAI_BASE_URL", "https://current.invalid/v1/")
	t.Setenv("OPENAI_MODEL", "configured-model")
	for _, tc := range []struct {
		args        []string
		host, model string
	}{
		{[]string{"--", "hello"}, "current.invalid", "configured-model"},
		{[]string{"--base-url", "https://flag.invalid/v1/", "--model", "flag-model", "--", "hello"}, "flag.invalid", "flag-model"},
	} {
		_, _, err := executeTest(t, tc.args, "", func(r *http.Request) (*http.Response, error) {
			var body map[string]any
			json.NewDecoder(r.Body).Decode(&body)
			if r.URL.Host != tc.host || body["model"] != tc.model {
				t.Errorf("url=%s body=%v", r.URL, body)
			}
			return fakeResponse(r, 200, "application/json", responseFixture), nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("OPENAI_BASE_URL", "")
	_, _, err := executeTest(t, []string{"--", "hello"}, "", func(r *http.Request) (*http.Response, error) {
		if r.URL.Host != "legacy.invalid" {
			t.Errorf("url=%s", r.URL)
		}
		return fakeResponse(r, 200, "application/json", responseFixture), nil
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestResponseStreaming(t *testing.T) {
	event := func(body string) string { return "data: " + body + "\n\n" }
	delta := event(`{"type":"response.output_text.delta","delta":"hello "}`) + event(`{"type":"response.output_text.delta","delta":"world"}`)
	completed := event(`{"type":"response.completed","response":` + responseFixture + `}`)
	for _, tc := range []struct{ name, body, format, want, errorText string }{
		{"text", delta + completed, "text", "hello world\n", ""},
		{"json", delta + completed, "json", responseFixture + "\n", ""},
		{"truncated", delta, "text", "hello world", "before completion"},
		{"malformed", event(`{bad json`), "text", "", "response stream"},
		{"failed", event(`{"type":"response.failed","response":{"status":"failed","error":{"message":"synthetic failure"}}}`), "text", "", "synthetic failure"},
		{"incomplete", event(`{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}`), "text", "", "max_output_tokens"},
		{"error", event(`{"type":"error","message":"synthetic error"}`), "text", "", "synthetic error"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, _, err := executeTest(t, []string{"--stream", "--output", tc.format, "--", "hello"}, "", func(r *http.Request) (*http.Response, error) {
				return fakeResponse(r, 200, "text/event-stream", tc.body), nil
			})
			if out != tc.want {
				t.Errorf("out=%q want=%q", out, tc.want)
			}
			if tc.errorText == "" && err != nil || tc.errorText != "" && (err == nil || !strings.Contains(err.Error(), tc.errorText)) {
				t.Errorf("err=%v", err)
			}
		})
	}
}

type brokenWriter struct{}

func (brokenWriter) Write(p []byte) (int, error) { return 0, io.ErrClosedPipe }
func TestOutputFailurePropagates(t *testing.T) {
	cmd := newRootCommand(option.WithAPIKey("synthetic-key"), option.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return fakeResponse(r, 200, "application/json", responseFixture), nil
	})}))
	cmd.SetArgs([]string{"--", "hello"})
	cmd.SetOut(brokenWriter{})
	if err := cmd.ExecuteContext(t.Context()); !errors.Is(err, io.ErrClosedPipe) {
		t.Fatalf("err=%v", err)
	}
}

func TestRequestCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cmd := newRootCommand(option.WithAPIKey("synthetic-key"), option.WithMaxRetries(0), option.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		cancel()
		<-r.Context().Done()
		return nil, r.Context().Err()
	})}))
	cmd.SetArgs([]string{"--", "hello"})
	cmd.SetOut(io.Discard)
	if err := cmd.ExecuteContext(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("err=%v", err)
	}
}

func TestRunExitCodes(t *testing.T) {
	for _, tc := range []struct {
		args   []string
		cancel bool
		code   int
	}{
		{[]string{"--help"}, false, 0}, {[]string{"--invalid"}, false, 1}, {[]string{"--", "hello"}, true, 130},
	} {
		ctx, cancel := context.WithCancel(t.Context())
		if tc.cancel {
			cancel()
		}
		var out, errOut bytes.Buffer
		code := run(ctx, tc.args, strings.NewReader(""), &out, &errOut)
		cancel()
		if code != tc.code {
			t.Errorf("args=%v code=%d stderr=%s", tc.args, code, errOut.String())
		}
	}
}

func TestPromptLimitAndCanceledRead(t *testing.T) {
	_, err := readPrompt(t.Context(), strings.NewReader(strings.Repeat("x", maxPromptBytes+1)), nil)
	if err == nil {
		t.Fatal("expected oversized prompt error")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := readPrompt(ctx, strings.NewReader("input"), nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func Example() {
	fmt.Println("openai responses create 'Hello' --output json")
	// Output: openai responses create 'Hello' --output json
}

func TestRefusalText(t *testing.T) {
	fixture := `{"id":"resp_refusal","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"refusal","refusal":"Synthetic refusal."}]}]}`
	for _, args := range [][]string{{"responses", "create", "hello"}, {"responses", "get", "resp_refusal"}} {
		out, _, err := executeTest(t, args, "", func(r *http.Request) (*http.Response, error) {
			return fakeResponse(r, 200, "application/json", fixture), nil
		})
		if err != nil || out != "Synthetic refusal.\n" {
			t.Fatalf("out=%q err=%v", out, err)
		}
	}
}

func TestRetiredCommandNeverBecomesPrompt(t *testing.T) {
	for _, args := range [][]string{{"workflow"}, {"workflow", "run", "private.json"}, {"workflow", "check", "private.json"}} {
		out, _, err := executeTest(t, args, "private", func(*http.Request) (*http.Response, error) {
			t.Fatal("retired command reached the API")
			return nil, nil
		})
		if err == nil || !strings.Contains(err.Error(), "removed") || out != "" {
			t.Fatal(args, out, err)
		}
	}
}

func TestResponseEvents(t *testing.T) {
	const first = `{"type":"response.output_text.delta","delta":"a\nb","sequence_number":4,"extra":true}`
	const last = `{"type":"response.completed","response":` + responseFixture + `}`
	for _, complete := range []bool{false, true} {
		body, want := "data: "+first+"\n\n", first+"\n"
		if complete {
			body += "data: " + last + "\n\n"
			want += last + "\n"
		}
		out, _, err := executeTest(t, []string{"responses", "create", "hi", "--events"}, "", func(r *http.Request) (*http.Response, error) {
			b, _ := io.ReadAll(r.Body)
			if !bytes.Contains(b, []byte(`"stream":true`)) {
				t.Fatal(string(b))
			}
			return fakeResponse(r, 200, "text/event-stream", body), nil
		})
		if (err == nil) != complete || out != want {
			t.Fatal(err, out)
		}
	}
}

func TestDeleteResponsePreview(t *testing.T) {
	calls := 0
	transport := func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Method != "DELETE" || r.URL.Path != "/v1/responses/resp_test" {
			t.Fatal(r.URL)
		}
		return fakeResponse(r, 200, "application/json", `{"deleted":true}`), nil
	}
	for _, args := range [][]string{{"get", ".."}, {"delete", "..", "--apply"}, {"delete", "resp_test", "--stream", "--apply"}} {
		if _, _, err := executeTest(t, append([]string{"responses"}, args...), "", transport); err == nil || calls != 0 {
			t.Fatal(err, calls)
		}
	}
	args := []string{"responses", "delete", "resp_test", "-o", "json"}
	out, _, err := executeTest(t, args, "", transport)
	if err != nil || calls != 0 || !strings.Contains(out, `"deleted":false`) {
		t.Fatal(out, err, calls)
	}
	out, _, err = executeTest(t, append(args, "--apply"), "", transport)
	if err != nil || calls != 1 || !strings.Contains(out, `"deleted":true`) {
		t.Fatal(out, err, calls)
	}
}
