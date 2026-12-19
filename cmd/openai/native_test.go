//go:build !wasm

package main

import (
	"bytes"
	"context"
	"errors"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

func TestMain(m *testing.M) {
	// A detached test worker re-executes the test binary with the real CLI arguments.
	if len(os.Args) > 3 && os.Args[1] == "daemon" && os.Args[2] == "serve" && os.Args[3] == "--notify-ready" {
		main()
		return
	}
	if os.Getenv("OPENAI_CODEX_TUI_FAKE") == "1" && len(os.Args) == 2 && os.Args[1] == "app-server" {
		runCodexTUITestHelper()
		os.Exit(0)
	}
	if os.Getenv("OPENAI_CODEX_EXEC_HELPER") == "1" && len(os.Args) > 1 && os.Args[1] == "exec" {
		runCodexExecTestHelper()
		os.Exit(0)
	}
	if os.Getenv("OPENAI_CLI_PTY_HELPER") == "1" {
		os.Args = []string{"openai", "--legacy"}
		if os.Getenv("OPENAI_CLI_PTY_MODE") == "tui" {
			os.Args = []string{"openai", "--temporary"}
		}
		if os.Getenv("OPENAI_CLI_PTY_MODE") == "chat" {
			os.Args = append(os.Args, "chat", "--temporary")
		}
		main()
	}

	for _, key := range []string{"OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL", "OPENAI_API_URL", "OPENAI_MODEL"} {
		os.Unsetenv(key)
	}
	os.Exit(m.Run())
}

func TestProcessExitCodes(t *testing.T) {
	if os.Getenv("OPENAI_CLI_TEST_HELPER") == "1" {
		args := strings.Split(os.Getenv("OPENAI_CLI_TEST_ARGS"), " ")
		os.Exit(run(context.Background(), args, strings.NewReader(""), os.Stdout, os.Stderr))
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		args string
		code int
	}{{"--help", 0}, {"--invalid", 1}, {"responses get", 1}} {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		cmd := exec.CommandContext(ctx, executable, "-test.run=^TestProcessExitCodes$")
		// Explicit environment: no inherited API keys, credentials, or SDK config.
		cmd.Env = []string{"OPENAI_CLI_TEST_HELPER=1", "OPENAI_CLI_TEST_ARGS=" + tc.args}
		var out, errOut bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &errOut
		err := cmd.Run()
		cancel()
		code := 0
		if err != nil {
			var ee *exec.ExitError
			if !errors.As(err, &ee) {
				t.Fatal(err)
			}
			code = ee.ExitCode()
		}
		if code != tc.code {
			t.Errorf("%s: code=%d stderr=%s", tc.args, code, errOut.String())
		}
		if code != 0 && (out.Len() != 0 || !strings.HasPrefix(errOut.String(), "openai:")) {
			t.Errorf("stdout=%q stderr=%q", out.String(), errOut.String())
		}
	}
}

func TestCleanupAfterCancellation(t *testing.T) {
	var paths []string
	client := openai.NewClient(option.WithAPIKey("synthetic-key"), option.WithHTTPClient(&http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Context().Err() != nil {
			t.Error("cleanup inherited cancellation")
		}
		if r.Method != "DELETE" {
			t.Errorf("method=%s", r.Method)
		}
		paths = append(paths, r.URL.Path)
		if strings.HasSuffix(r.URL.Path, "first") {
			return fakeResponse(r, 500, "application/json", `{"error":{"message":"synthetic failure"}}`), nil
		}
		return fakeResponse(r, 204, "application/json", ""), nil
	})}))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	err := cleanupResponses(ctx, &client, []string{"first", "second"})
	if err == nil || !strings.Contains(err.Error(), "first") || len(paths) != 2 {
		t.Fatalf("paths=%v err=%v", paths, err)
	}
}
