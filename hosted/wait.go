// Package hosted works with background responses on a caller's existing SDK client.
package hosted

import (
	"context"
	"errors"
	"regexp"
	"time"

	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/internal/httpguard"
)

var idPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,256}$`)

// Wait polls until a terminal status or an error. It returns the terminal
// response even for failed, cancelled or incomplete work. Check Status.
// Cancelling ctx stops polling without cancelling the hosted request.
func Wait(ctx context.Context, service *responses.ResponseService, id string) (*responses.Response, error) {
	if service == nil || !idPattern.MatchString(id) {
		return nil, errors.New("expected a response service and valid ID")
	}
	delay := time.Second
	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		r, err := service.Get(ctx, id, responses.ResponseGetParams{}, httpguard.LimitJSONResponse(32<<20, 64<<10))
		if err != nil {
			return nil, err
		}
		if r == nil || r.ID != id {
			return nil, errors.New("unexpected response ID")
		}
		switch r.Status {
		case "completed", "failed", "incomplete", "cancelled":
			return r, nil
		case "queued", "in_progress":
		default:
			return nil, errors.New("unknown response status")
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(delay):
			delay = min(delay*2, 10*time.Second)
		}
	}
}
