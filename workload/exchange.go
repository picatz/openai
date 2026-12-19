// Package workload exchanges a projected workload identity for a short-lived
// OpenAI access token. It does not use interactive account credentials.
package workload

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/openai/openai-go/v3/auth"
)

// Config identifies the enrolled OpenAI workload identity and target account.
type Config struct {
	IdentityProviderID string
	ServiceAccountID   string
	SubjectType        auth.SubjectTokenType
	// Transport must be trusted with both tokens. Nil uses http.DefaultTransport.
	Transport http.RoundTripper
}

type subject struct {
	kind  auth.SubjectTokenType
	value string
}

func (s subject) TokenType() auth.SubjectTokenType { return s.kind }
func (s subject) GetToken(ctx context.Context, _ auth.HTTPDoer) (string, error) {
	return s.value, ctx.Err()
}

func visible(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < 33 || r > 126 {
			return false
		}
	}
	return true
}

// Exchange reads a single subject token (up to 64 KiB) and performs a one-shot
// exchange. Provide a finite reader. Use the SDK's WithWorkloadIdentity option
// for automatic refresh in long-running clients.
func (c Config) Exchange(ctx context.Context, r io.Reader) (string, error) {
	if !visible(c.IdentityProviderID) || !visible(c.ServiceAccountID) {
		return "", errors.New("provide both an identity provider ID and a service account ID")
	}
	if c.SubjectType != auth.SubjectTokenTypeID && c.SubjectType != auth.SubjectTokenTypeJWT {
		return "", errors.New("select subject type id or jwt")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	const size = 64 << 10
	b, err := io.ReadAll(io.LimitReader(r, size+1))
	if err != nil || len(b) > size {
		return "", errors.New("could not read a subject token up to 64 KiB")
	}
	value := strings.TrimSuffix(strings.TrimSuffix(string(b), "\n"), "\r")
	if !visible(value) || strings.Count(value, ".") != 2 {
		return "", errors.New("expected a single compact signed token")
	}
	for part := range strings.SplitSeq(value, ".") {
		if part == "" {
			return "", errors.New("missing token segment")
		}
	}
	client, err := auth.NewWorkloadIdentityAuth(auth.WorkloadIdentity{IdentityProviderID: c.IdentityProviderID, ServiceAccountID: c.ServiceAccountID, Provider: subject{c.SubjectType, value}})
	if err != nil {
		return "", errors.New("invalid workload identity configuration")
	}
	token, err := client.GetToken(ctx, &http.Client{Transport: c.Transport, Timeout: 30 * time.Second})
	if ctx.Err() != nil {
		return "", ctx.Err()
	}
	if err != nil || !visible(token) {
		return "", errors.New("workload exchange failed; check the issuer, audience and service account binding")
	}
	return token, nil
}
