//go:build !wasm

package main

import (
	"io"
	"mime"
	"mime/quotedprintable"
	"net/mail"
	"strings"
	"testing"
)

func TestDotDraft(t *testing.T) {
	t.Setenv("CHATGPT_DOT_EMAIL", "editor@team.dotmail.com")
	t.Setenv("CHATGPT_ADMIN_KEY", "")
	call := func(flags ...string) (string, error) {
		out, _, err := executeTest(t, append([]string{"workspace", "dots", "draft"}, flags...), "Review café notes.\nBcc: body only", nil)
		return out, err
	}
	out, err := call("--subject", "Café")
	if err != nil {
		t.Fatal(err)
	}
	m, err := mail.ReadMessage(strings.NewReader(out))
	if err != nil {
		t.Fatal(err)
	}
	subject, err := new(mime.WordDecoder).DecodeHeader(m.Header.Get("Subject"))
	if err != nil || subject != "Café" || m.Header.Get("To") != "editor@team.dotmail.com" || m.Header.Get("X-Unsent") != "1" || m.Header.Get("Bcc") != "" {
		t.Fatal(m.Header, err)
	}
	b, err := io.ReadAll(quotedprintable.NewReader(m.Body))
	if err != nil || string(b) != "Review café notes.\r\nBcc: body only" {
		t.Fatal(string(b), err)
	}
	for _, bad := range []string{"someone@otherdotmail.com", "a@dotmail.com,other@example.com", "a@dotmail.com\r\nCc: other@dotmail.com", "a@dotmail.com.example", "a@.dotmail.com"} {
		if out, err := call("--to", bad); err == nil || out != "" {
			t.Fatal("accepted", bad)
		}
	}
	if out, err := call("--subject", "x\nBcc: other@dotmail.com"); err == nil || out != "" {
		t.Fatal("accepted injected header")
	}
}
