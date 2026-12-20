package workspace

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// UsageLimits holds the default monthly caps inherited by workspace users.
// An absent default is distinct from an explicitly unlimited cap.
type UsageLimits struct {
	Object  string       `json:"object,omitempty"`
	ID      string       `json:"id"`
	Default []UsageLimit `json:"default_user_monthly_usage_limit"`
}

type UsageLimit struct {
	ExpiresAt *time.Time   `json:"limit_expires_at,omitempty"`
	Type      string       `json:"type"`
	Amount    *LimitAmount `json:"limit_amount,omitempty"`
	Credits   *int64       `json:"limit"` // Legacy equivalent. Prefer Amount when present.
}

// LimitAmount keeps exact billing decimals, including trailing zeroes.
type LimitAmount struct {
	Amount string `json:"amount"`
	Unit   string `json:"unit"`
}

var decimalAmount = regexp.MustCompile(`^(0|[1-9][0-9]*)(\.[0-9]{1,10})?$`)

func (l UsageLimit) valid() bool {
	if l.Type == "unlimited" {
		return l.Amount == nil && l.Credits == nil
	}
	if l.Type != "limited" || l.Credits != nil && (*l.Credits < 0 || *l.Credits > 2147483647) {
		return false
	}
	if l.Amount == nil {
		return l.Credits != nil
	}
	if !decimalAmount.MatchString(l.Amount.Amount) {
		return false
	}
	switch l.Amount.Unit {
	case "usd":
		return true
	case "credit":
		n, fraction, _ := strings.Cut(l.Amount.Amount, ".")
		_, err := strconv.ParseInt(n, 10, 32)
		return err == nil && strings.Trim(fraction, "0") == ""
	}
	return false
}

// UsageLimits reads workspace defaults. Overrides for individual users and groups
// are not included. Requires chatgpt.enterprise.usage_limit.read.
func (a *Admin) UsageLimits(ctx context.Context) (UsageLimits, error) {
	var result UsageLimits
	if err := a.request(ctx, http.MethodGet, "usage_limits/workspace", &result); err != nil {
		return UsageLimits{}, err
	}
	if !strings.EqualFold(result.ID, a.workspace) || result.Object != "" && result.Object != "workspace.usage_limit" {
		return UsageLimits{}, errInvalid
	}
	for i := range result.Default {
		l := &result.Default[i]
		if l.Type == "" {
			l.Type = "limited"
		}
		if !l.valid() {
			return UsageLimits{}, errInvalid
		}
	}
	return result, nil
}

// MonthlyUsage reports the current calendar month for one workspace user.
// Missing usage and missing limits are distinct from zero and unlimited.
type MonthlyUsage struct {
	Object        string       `json:"object,omitempty"`
	ID            string       `json:"id"`
	AccountUserID string       `json:"account_user_id"`
	Effective     *UsageLimit  `json:"effective_monthly_usage_limit"`
	Amount        *UsageAmount `json:"current_month_usage_amount"`
	Usage         *json.Number `json:"current_month_usage"`
	Unit          string       `json:"current_month_usage_unit,omitempty"`
}

// UsageAmount preserves the provider's numeric precision and native billing unit.
type UsageAmount struct {
	Amount json.Number `json:"amount"`
	Unit   string      `json:"unit"`
}

var userID = regexp.MustCompile(`^user-[a-zA-Z0-9_-]+$`)

// MonthlyUsage reads one user's effective limit and spend. It requires
// chatgpt.enterprise.usage_limit.read on the selected workspace.
func (a *Admin) MonthlyUsage(ctx context.Context, id string) (MonthlyUsage, error) {
	if !userID.MatchString(id) {
		return MonthlyUsage{}, errors.New("expected a ChatGPT user ID")
	}
	var u MonthlyUsage
	if err := a.request(ctx, http.MethodGet, "usage_limits/users/"+id+"/monthly-usage", &u); err != nil {
		return MonthlyUsage{}, err
	}
	if u.ID != id || u.AccountUserID == "" || u.Object != "" && u.Object != "workspace.user.usage_limit.monthly_usage" {
		return MonthlyUsage{}, errInvalid
	}
	if l := u.Effective; l != nil {
		if l.Type == "" {
			l.Type = "limited"
		}
		if !l.valid() {
			return MonthlyUsage{}, errInvalid
		}
	}
	if u.Amount != nil && (u.Amount.Amount == "" || u.Amount.Unit != "usd" && u.Amount.Unit != "credit") {
		return MonthlyUsage{}, errInvalid
	}
	if (u.Usage != nil || u.Unit != "") && u.Unit != "usd" && u.Unit != "credit" {
		return MonthlyUsage{}, errInvalid
	}
	return u, nil
}
