//go:build !wasm

package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3/auth"
)

func TestWorkloadExchange(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "unrelated")
	for _, tc := range []struct {
		kind, input   string
		status, calls int
	}{
		{"id", "one.two.three\n", 200, 1}, {"jwt", "one.two.three\r\n", 200, 1}, {"jwt", "one.two.three", 307, 1}, {"id", "one.two.three", 401, 1},
		{"id", "one.two.three\nother", 0, 0}, {"other", "one.two.three", 0, 0}, {"id", strings.Repeat("a", 65537), 0, 0},
	} {
		calls := 0
		cmd := newWorkloadCommand(roundTripFunc(func(r *http.Request) (*http.Response, error) {
			calls++
			if calls > 1 || r.Method != "POST" || r.URL.String() != "https://auth.openai.com/oauth/token" || r.Header.Get("Authorization") != "" {
				t.Fatal("unexpected exchange request")
			}
			var body map[string]string
			kind := auth.IDTokenType
			if tc.kind == "jwt" {
				kind = auth.JWTTokenType
			}
			if json.NewDecoder(r.Body).Decode(&body) != nil || body["subject_token_type"] != kind || body["subject_token"] != "one.two.three" || body["identity_provider_id"] != "idp" || body["service_account_id"] != "sa" {
				t.Fatal("incorrect exchange body")
			}
			res := fakeResponse(r, tc.status, "application/json", `{"access_token":"temporary","expires_in":3600,"error":"one.two.three"}`)
			if tc.status == 307 {
				res.Header.Set("Location", "https://other.invalid")
			}
			return res, nil
		}))
		cmd.SilenceUsage = true
		cmd.SetIn(strings.NewReader(tc.input))
		var out, diag bytes.Buffer
		cmd.SetOut(&out)
		cmd.SetErr(&diag)
		cmd.SetArgs([]string{"--identity-provider", "idp", "--service-account", "sa", "--subject-type", tc.kind})
		err := cmd.ExecuteContext(t.Context())
		if calls != tc.calls {
			t.Fatal(calls)
		}
		if tc.status == 200 {
			if err != nil || out.String() != "temporary\n" || diag.Len() != 0 {
				t.Fatal("unexpected exchange output", err)
			}
		} else if err == nil || out.Len() != 0 || strings.Contains(diag.String()+err.Error(), "one.two.three") || strings.Contains(diag.String()+err.Error(), "temporary") {
			t.Fatal("expected sanitized failure", tc.status, err, out.Len())
		}
	}
}
