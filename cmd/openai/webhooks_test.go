//go:build !wasm

package main

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"net/http"
	"strconv"
	"testing"
	"time"
)

func TestVerifyWebhook(t *testing.T) {
	const payload = "{\"type\":\"response.completed\"}\n"
	const key = "synthetic webhook fixture"
	t.Setenv("OPENAI_WEBHOOK_SECRET", "whsec_"+base64.StdEncoding.EncodeToString([]byte(key)))
	t.Setenv("OPENAI_WEBHOOK_ID", "wh_example")
	t.Setenv("OPENAI_BASE_URL", "invalid")
	for _, tc := range []struct {
		signed, body string
		age          time.Duration
		ok           bool
	}{
		{payload, payload, 0, true}, {payload, payload + " ", 0, false}, {payload, payload, time.Hour, false}, {payload, payload, -time.Hour, false}, {"{}{}", "{}{}", 0, false},
	} {
		timestamp := strconv.FormatInt(time.Now().Add(-tc.age).Unix(), 10)
		t.Setenv("OPENAI_WEBHOOK_TIMESTAMP", timestamp)
		mac := hmac.New(sha256.New, []byte(key))
		mac.Write([]byte("wh_example." + timestamp + "." + tc.signed))
		t.Setenv("OPENAI_WEBHOOK_SIGNATURE", "v1,"+base64.StdEncoding.EncodeToString(mac.Sum(nil)))
		out, _, err := executeTest(t, []string{"webhooks", "verify"}, tc.body, func(*http.Request) (*http.Response, error) { t.Fatal("network"); return nil, nil })
		if (err == nil) != tc.ok || tc.ok && out != tc.body || !tc.ok && out != "" {
			t.Fatal(err, out)
		}
	}
}
