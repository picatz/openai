// Package oidc verifies the ID token in a browser authorization code flow.
package oidc

import (
	"context"
	"errors"
	"time"

	"github.com/picatz/jose/pkg/jwa"
	"github.com/picatz/jose/pkg/jwt"
)

// Subject returns the verified identity for this login attempt. The issuer,
// keys and signing algorithm are trusted configuration, never token input.
func Subject(ctx context.Context, keys jwt.KeySource, issuer, clientID, nonce, raw string) (string, error) {
	invalid := errors.New("invalid OIDC identity")
	if issuer == "" || clientID == "" || nonce == "" {
		return "", invalid
	}
	verifier := jwt.Verifier{Issuer: issuer, Audience: clientID, Keys: keys, Algorithms: []jwa.Algorithm{jwa.RS256}, Leeway: time.Nanosecond}
	token, err := verifier.Verify(ctx, raw)
	if err != nil {
		return "", invalid
	}
	claims := token.Claims
	sub, _ := claims[jwt.Subject].(string)
	if sub == "" || claims["nonce"] != nonce {
		return "", invalid
	}
	// Only the requesting client is trusted as the authorized party.
	azp, present := claims["azp"]
	aud, _ := claims[jwt.Audience].([]string)
	if (present || len(aud) > 1) && azp != clientID {
		return "", invalid
	}
	return sub, nil
}
