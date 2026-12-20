package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"testing/synctest"
)

func TestBackgroundResponse(t *testing.T) {
	for _, persistent := range []bool{false, true} {
		args := []string{"responses", "submit", "--model", "example", "hello"}
		if persistent {
			args = append(args, "--persistent")
		}
		out, _, err := executeTest(t, args, "", func(r *http.Request) (*http.Response, error) {
			var request map[string]any
			if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
				t.Fatal(err)
			}
			if request["background"] != true || request["store"] != false || request["input"] != "hello" || r.Method != "POST" || r.URL.Path != "/v1/responses" {
				t.Fatal(request)
			}
			tools, _ := json.Marshal(request["tools"])
			reasoning, _ := json.Marshal(request["reasoning"])
			if persistent {
				if string(tools) != `[{"type":"clock"}]` || string(reasoning) != `{"experimental":{"persistent":{"deadline":"24h"}}}` {
					t.Fatal(request)
				}
			} else if string(tools) != "null" || string(reasoning) != "null" {
				t.Fatal(request)
			}
			return fakeResponse(r, 200, "application/json", `{"id":"resp_x","status":"queued"}`), nil
		})
		if err != nil || out != "resp_x\n" {
			t.Fatal(out, err)
		}
	}
	out, _, err := executeTest(t, []string{"responses", "cancel", "resp_x"}, "", func(r *http.Request) (*http.Response, error) {
		if r.Method != "POST" || r.URL.Path != "/v1/responses/resp_x/cancel" {
			t.Fatal(r.URL)
		}
		return fakeResponse(r, 200, "application/json", `{"id":"resp_x","status":"cancelled"}`), nil
	})
	if err != nil || out != "cancelled\n" {
		t.Fatal(err, out)
	}
	for _, args := range [][]string{{"submit", "--persistent", "hello"}, {"cancel", ".."}, {"submit", "--web-search", "hello"}} {
		_, _, err := executeTest(t, append([]string{"responses"}, args...), "", func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		if err == nil {
			t.Fatal(args)
		}
	}
}

func TestHostedWait(t *testing.T) {
	for _, status := range []string{"completed", "failed", "incomplete", "cancelled"} {
		synctest.Test(t, func(t *testing.T) {
			calls := 0
			out, _, err := executeTest(t, []string{"responses", "wait", "resp_x", "-o", "json"}, "", func(r *http.Request) (*http.Response, error) {
				if r.Method != "GET" || r.URL.Path != "/v1/responses/resp_x" {
					t.Fatal(r.URL)
				}
				st := []string{"queued", "in_progress", status}[calls]
				calls++
				return fakeResponse(r, 200, "application/json", `{"id":"resp_x","status":"`+st+`"}`), nil
			})
			if calls != 3 || !strings.Contains(out, status) || (err == nil) != (status == "completed") {
				t.Fatal(out, err)
			}
		})
	}
}
