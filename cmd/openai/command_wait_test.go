//go:build !wasm

package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func TestAgentWait(t *testing.T) {
	t.Setenv("AGENT_ACCESS_TOKEN", "agent")
	for _, status := range []string{"completed", "failed", "suspended", "unknown", "timeout"} {
		t.Run(status, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				timeout := time.Minute
				if status == "timeout" {
					timeout = time.Second
				}
				start := time.Now()
				var out bytes.Buffer
				calls := 0
				cmd := newWorkspaceCommand(&application{output: "json", timeout: timeout}, roundTripFunc(func(r *http.Request) (*http.Response, error) {
					if r.Method != "GET" || r.URL.Path != "/v1/workspace_agents/agtch_1/runs/apirun_1" {
						t.Fatal(r.URL)
					}
					calls++
					if calls > 3 {
						t.Fatal("polled after stop")
					}
					state := []string{"queued", "in_progress", status}[calls-1]
					return fakeResponse(r, 200, "application/json", fmt.Sprintf(`{"object":"workspace_agent.trigger_run","api_trigger_id":"agtch_1","id":"apirun_1","status":%q}`, state)), nil
				}))
				cmd.SetOut(&out)
				cmd.SilenceUsage = true
				cmd.SilenceErrors = true
				cmd.SetArgs([]string{"agents", "wait", "agtch_1", "apirun_1"})
				err := cmd.ExecuteContext(t.Context())
				if status == "timeout" {
					if !errors.Is(err, context.DeadlineExceeded) || calls != 1 || out.Len() != 0 {
						t.Fatal(err, calls, out.String())
					}
					return
				}
				if (err == nil) != (status == "completed") || calls != 3 || time.Since(start) != 10*time.Second || !strings.Contains(out.String(), `"status":"`+status+`"`) {
					t.Fatal(err, calls, out.String())
				}
			})
		})
	}
}
