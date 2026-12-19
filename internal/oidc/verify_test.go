package oidc

import (
	"testing"
	"time"

	"github.com/picatz/jose/pkg/header"
	"github.com/picatz/jose/pkg/josetest"
	"github.com/picatz/jose/pkg/jwa"
	"github.com/picatz/jose/pkg/jwt"
)

func TestSubject(t *testing.T) {
	key := josetest.Key(t, jwa.RS256)
	keys := jwt.Keys{{ID: "one", Public: key.Public()}}
	for _, tc := range []struct {
		name, field string
		value       any
		ok          bool
	}{
		{"valid", "azp", "client", true},
		{"different party", "azp", "someone-else", false},
		{"different nonce", "nonce", "other", false},
		{"missing subject", "sub", "", false},
		{"expired", "exp", time.Now().Add(-time.Hour), false},
		{"issuer", "iss", "other", false},
		{"audience", "aud", "other", false},
		{"multiple audiences without party", "aud", []string{"client", "other"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			claims := jwt.ClaimsSet{"iss": "issuer", "aud": "client", "sub": "alice", "nonce": "expected", "exp": time.Now().Add(time.Hour)}
			claims[tc.field] = tc.value
			tok, err := jwt.New(header.Parameters{header.Algorithm: jwa.RS256, header.KeyID: "one"}, claims, key)
			if err != nil {
				t.Fatal(err)
			}
			sub, err := Subject(t.Context(), keys, "issuer", "client", "expected", tok.String())
			if tc.ok && (sub != "alice" || err != nil) || !tc.ok && (sub != "" || err == nil) {
				t.Fatalf("subject=%q err=%v", sub, err)
			}
		})
	}
}
