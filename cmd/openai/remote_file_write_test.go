package main

import (
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestRemoteFileUpload(t *testing.T) {
	const payload = "\xff\x00a"
	out, _, err := executeTest(t, []string{"files", "upload", "--name", "data.bin"}, payload, func(r *http.Request) (*http.Response, error) {
		if r.Method != "POST" || r.URL.Path != "/v1/files" {
			t.Fatal(r.URL)
		}
		f, h, err := r.FormFile("file")
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		b, err := io.ReadAll(f)
		if err != nil || string(b) != payload || h.Filename != "data.bin" || r.FormValue("purpose") != "user_data" {
			t.Fatal(err, h, r.Form)
		}
		return fakeResponse(r, 200, "application/json", fileFixture), nil
	})
	if err != nil || out != "file-X\n" {
		t.Fatal(out, err)
	}
	for _, name := range []string{"", "../file", "a\r\nb", "a\\b"} {
		_, _, err := executeTest(t, []string{"files", "upload", "--name", name}, payload, func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		if err == nil {
			t.Fatal(name)
		}
	}
}

func TestRemoteFileDelete(t *testing.T) {
	for _, tc := range []struct {
		apply       bool
		id, methods string
		ok          bool
	}{
		{false, "file-X", "GET", true}, {true, "file-Y", "GET", false}, {true, "file-X", "GETDELETE", true},
	} {
		args := []string{"files", "delete", tc.id, "-o", "json"}
		if tc.apply {
			args = append(args, "--apply")
		}
		var methods string
		out, _, err := executeTest(t, args, "", func(r *http.Request) (*http.Response, error) {
			methods += r.Method
			if r.URL.Path != "/v1/files/"+tc.id {
				t.Fatal(r.URL)
			}
			if r.Method == "GET" {
				return fakeResponse(r, 200, "application/json", fileFixture), nil
			}
			return fakeResponse(r, 200, "application/json", `{"id":"file-X","deleted":true}`), nil
		})
		if methods != tc.methods || (err == nil) != tc.ok || tc.ok && strings.Contains(out, `"deleted":true`) != tc.apply {
			t.Fatal(methods, out, err)
		}
	}
}
