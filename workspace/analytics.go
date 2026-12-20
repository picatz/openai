package workspace

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"strconv"
	"time"
)

// Activity contains aggregate counts. Optional billing fields can be absent
// on workspaces whose billing model does not report them.
type Activity struct {
	Chats            *int64       `json:"chats"`
	Messages         *int64       `json:"messages"`
	Credits          *json.Number `json:"credits"`
	CostUSD          *json.Number `json:"cost_usd,omitempty"`
	EstimatedCostUSD *json.Number `json:"estimated_cost_usd,omitempty"`
}
type ClientUsage struct {
	ClientID string `json:"client_id"`
	Activity
}
type DailyUsage struct {
	StartTime int64         `json:"start_time"`
	EndTime   int64         `json:"end_time"`
	Totals    Activity      `json:"totals"`
	Clients   []ClientUsage `json:"clients"`
	UserID    *string       `json:"user_id,omitempty"`
}
type UsagePage struct {
	Data     []DailyUsage `json:"data"`
	HasMore  bool         `json:"has_more"`
	NextPage string       `json:"next_page,omitempty"`
}

// Usage reads one page of workspace-wide usage over [from, until).
// Both times must be UTC day boundaries. Requires enterprise.analytics.usage.read.
func (a *Admin) Usage(ctx context.Context, from, until time.Time, page string) (UsagePage, error) {
	if from.Unix() < 0 || !until.After(from) || !from.Equal(from.Truncate(24*time.Hour)) || !until.Equal(until.Truncate(24*time.Hour)) {
		return UsagePage{}, errors.New("expected an increasing range of UTC dates")
	}
	q := url.Values{"start_time": {strconv.FormatInt(from.Unix(), 10)}, "end_time": {strconv.FormatInt(until.Unix(), 10)}, "group": {"workspace"}, "limit": {"31"}}
	if page != "" {
		q.Set("page", page)
	}
	var raw struct {
		Data     []DailyUsage `json:"data"`
		HasMore  *bool        `json:"has_more"`
		NextPage string       `json:"next_page"`
	}
	if err := a.requestPath(ctx, http.MethodGet, "analytics/workspaces/"+a.workspace+"/usage?"+q.Encode(), &raw); err != nil {
		return UsagePage{}, err
	}
	if raw.Data == nil || raw.HasMore == nil || *raw.HasMore && (raw.NextPage == "" || raw.NextPage == page) {
		return UsagePage{}, errInvalid
	}
	for _, day := range raw.Data {
		if day.UserID != nil || day.StartTime < from.Unix() || day.EndTime > until.Unix() || day.EndTime-day.StartTime != 86400 || day.Totals.Chats == nil || day.Totals.Messages == nil || day.Clients == nil {
			return UsagePage{}, errInvalid
		}
		for _, c := range day.Clients {
			if c.ClientID == "" || c.Chats == nil || c.Messages == nil {
				return UsagePage{}, errInvalid
			}
		}
	}
	return UsagePage{raw.Data, *raw.HasMore, raw.NextPage}, nil
}
