package workspace

import (
	"context"
	"errors"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
)

type User struct {
	ID          string `json:"id"`
	Email       string `json:"email"`
	Name        string `json:"name"`
	Role        string `json:"role"`
	SeatType    string `json:"seat_type"`
	SCIMManaged bool   `json:"is_scim_managed"`
}
type Group struct {
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	Name        string `json:"name"`
	Source      string `json:"source"`
	MemberCount int    `json:"member_count"`
}
type Member struct {
	ID        string `json:"id"`
	Email     string `json:"email"`
	Name      string `json:"name"`
	Role      string `json:"role"`
	GroupRole string `json:"group_role,omitempty"`
	Status    string `json:"status"`
}

// DirectoryPage normalizes the user list's last_id and the directory's cursor.
// Pass Next unchanged to the same method when HasMore is true.
type DirectoryPage[T any] struct {
	Data    []T    `json:"data"`
	HasMore bool   `json:"has_more"`
	Next    string `json:"next,omitempty"`
}

func directory[T any](ctx context.Context, a *Admin, path string, limit int, next string, valid func(T) bool) (DirectoryPage[T], error) {
	var empty DirectoryPage[T]
	if limit < 1 || limit > 100 {
		return empty, errors.New("limit must be between 1 and 100")
	}
	q := url.Values{"limit": {strconv.Itoa(limit)}}
	key := "cursor"
	if path == "users" || path == "invites" {
		key = "after"
	}
	if next != "" {
		q.Set(key, next)
	}
	var raw struct {
		Data    []T    `json:"data"`
		HasMore *bool  `json:"has_more"`
		LastID  string `json:"last_id"`
		Cursor  string `json:"cursor"`
	}
	if err := a.request(ctx, http.MethodGet, path+"?"+q.Encode(), &raw); err != nil {
		return empty, err
	}
	if raw.HasMore == nil || raw.Data == nil {
		return empty, errInvalid
	}
	for _, item := range raw.Data {
		if !valid(item) {
			return empty, errInvalid
		}
	}
	result := DirectoryPage[T]{Data: raw.Data, HasMore: *raw.HasMore}
	if result.HasMore {
		result.Next = raw.Cursor
		if path == "users" || path == "invites" {
			result.Next = raw.LastID
		}
		if result.Next == "" || result.Next == next {
			return empty, errInvalid
		}
	}
	return result, nil
}

// ListUsers lists active human members, excluding service accounts.
func (a *Admin) ListUsers(ctx context.Context, limit int, next string) (DirectoryPage[User], error) {
	return directory(ctx, a, "users", limit, next, func(u User) bool { return u.ID != "" && u.Role != "" })
}

func (a *Admin) ListGroups(ctx context.Context, limit int, next string) (DirectoryPage[Group], error) {
	return directory(ctx, a, "groups", limit, next, func(g Group) bool { return groupID.MatchString(g.ID) && strings.EqualFold(g.WorkspaceID, a.workspace) })
}

var groupID = regexp.MustCompile(`^[a-zA-Z0-9_~-]+$`)

func (a *Admin) ListMembers(ctx context.Context, id string, limit int, next string) (DirectoryPage[Member], error) {
	if !groupID.MatchString(id) {
		return DirectoryPage[Member]{}, errors.New("invalid workspace group ID")
	}
	return directory(ctx, a, "groups/"+id+"/users", limit, next, func(m Member) bool { return m.ID != "" && m.Status != "" })
}

// Invite describes an invitation to a ChatGPT workspace.
type Invite struct {
	ID          string `json:"id"`
	Email       string `json:"email"`
	Status      string `json:"status"`
	Role        string `json:"role"`
	SeatType    string `json:"seat_type"`
	SCIMManaged bool   `json:"is_scim_managed"`
}

// ListInvites reads one page of pending, expired and attributed accepted invitations.
func (a *Admin) ListInvites(ctx context.Context, limit int, next string) (DirectoryPage[Invite], error) {
	return directory(ctx, a, "invites", limit, next, func(v Invite) bool { return v.ID != "" && v.Status != "" && v.Email != "" })
}

// ServiceAccount holds identity and activation state only.
type ServiceAccount struct {
	ID          string `json:"id"`
	WorkspaceID string `json:"workspace_id"`
	Name        string `json:"name"`
	Enabled     *bool  `json:"enabled"`
}

// ListServiceAccounts reads an inventory page without fetching credentials.
func (a *Admin) ListServiceAccounts(ctx context.Context, limit int, next string) (DirectoryPage[ServiceAccount], error) {
	return directory(ctx, a, "service-accounts", limit, next, func(s ServiceAccount) bool {
		return s.ID != "" && strings.EqualFold(s.WorkspaceID, a.workspace) && s.Enabled != nil
	})
}
