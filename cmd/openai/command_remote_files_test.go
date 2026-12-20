package main

import (
	"net/http"
	"strings"
	"testing"
)

const fileFixture = `{"id":"file-X","object":"file","filename":"a\tb","bytes":3,"purpose":"user_data","future":true}`

func TestRemoteFiles(t *testing.T) {
	for _, tc := range []struct{ args, path, body, want string }{
		{"list --limit 2 --after file-A --purpose user_data", "/files?after=file-A&limit=2&purpose=user_data", `{"data":[` + fileFixture + `],"has_more":true}`, "file-X\t3\tuser_data\ta�b\n"},
		{"get file-X -o json", "/files/file-X", fileFixture, fileFixture + "\n"},
		{"read file-X", "/files/file-X/content", "\x00\xffa", "\x00\xffa"},
	} {
		out, _, err := executeTest(t, append([]string{"files", "--base-url", "https://example.invalid/api"}, strings.Fields(tc.args)...), "", func(r *http.Request) (*http.Response, error) {
			if r.Method != "GET" || r.URL.RequestURI() != "/api"+tc.path {
				t.Fatal(r.URL)
			}
			mime := "application/json"
			if strings.HasSuffix(tc.path, "/content") {
				mime = "application/octet-stream"
			}
			return fakeResponse(r, 200, mime, tc.body), nil
		})
		if err != nil || out != tc.want {
			t.Fatal(tc.args, out, err)
		}
	}
	for _, args := range []string{"read ../a", "download file-X -o json", "get ..", "list --limit 0", "list --stream"} {
		_, _, err := executeTest(t, append([]string{"files"}, strings.Fields(args)...), "", func(*http.Request) (*http.Response, error) { t.Fatal("unexpected request"); return nil, nil })
		if err == nil {
			t.Fatal(args)
		}
	}
}
