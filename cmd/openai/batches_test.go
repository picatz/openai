package main

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

func TestBatches(t *testing.T) {
	const batch = `{"id":"batch_1","status":"completed","output_file_id":"file-out","error_file_id":"file-err"}`
	for _, tc := range []struct{ args, method, path, want string }{
		{"submit file-1", "POST", "", "batch_1\n"},
		{"get batch_1", "GET", "/batch_1", "batch_1\tcompleted\tfile-out\tfile-err\n"},
		{"cancel batch_1 -o json", "POST", "/batch_1/cancel", batch + "\n"},
		{"list --after batch_0", "GET", "?after=batch_0&limit=20", "batch_1\tcompleted\tfile-out\tfile-err\n"},
	} {
		out, _, err := executeTest(t, append([]string{"batches"}, strings.Fields(tc.args)...), "", func(r *http.Request) (*http.Response, error) {
			if r.Method != tc.method || r.URL.RequestURI() != "/v1/batches"+tc.path {
				t.Fatal(r.URL)
			}
			if tc.path == "" {
				var b map[string]string
				if json.NewDecoder(r.Body).Decode(&b) != nil || b["endpoint"] != "/v1/responses" || b["input_file_id"] != "file-1" || b["completion_window"] != "24h" {
					t.Fatal(b)
				}
			}
			body := batch
			if strings.HasPrefix(tc.args, "list") {
				body = `{"data":[` + batch + `]}`
			}
			return fakeResponse(r, 200, "application/json", body), nil
		})
		if err != nil || out != tc.want {
			t.Fatal(tc.args, out, err)
		}
	}
}
