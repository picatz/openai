//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/pagination"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

// Keep organization requests independent of inference credentials, custom
// base URLs, SDK environment headers and project selection.
func newOrgCommand(app *application, transport http.RoundTripper) *cobra.Command {
	var service openai.AdminOrganizationService
	var limit int64
	var after string
	var archived bool
	var project string
	org := &cobra.Command{Use: "org", Short: "Inspect your OpenAI API organization (requires OPENAI_ADMIN_KEY)",
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			if app.endpoint() != "https://api.openai.com/v1/" {
				return errors.New("org requires the standard OpenAI endpoint")
			}
			if app.output != "text" && app.output != "json" {
				return errors.New("output must be text or json")
			}
			if app.timeout < 0 {
				return errors.New("timeout must not be negative")
			}
			for _, name := range []string{"session", "temporary", "legacy", "stream", "web-search", "model", "history-dir"} {
				if cmd.Flags().Changed(name) {
					return fmt.Errorf("--%s is not supported by org", name)
				}
			}
			if limit < 1 || limit > 100 {
				return errors.New("--limit must be between 1 and 100")
			}
			key := strings.TrimSpace(os.Getenv("OPENAI_ADMIN_KEY"))
			if key == "" {
				return errors.New("set OPENAI_ADMIN_KEY to an organization admin key")
			}
			client := &http.Client{Timeout: app.timeout, Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
			service = openai.NewAdminOrganizationService(option.WithBaseURL("https://api.openai.com/v1/"), option.WithHTTPClient(client), option.WithAdminAPIKey(key), option.WithMaxRetries(0), httpguard.LimitJSONResponse(8<<20, 64<<10))
			return nil
		}}
	for _, kind := range []string{"projects", "users", "invites", "spend-alerts", "identity-providers"} {
		group := &cobra.Command{Use: kind, Short: "Inspect organization " + kind}
		list := &cobra.Command{Use: "list", Short: "List one page of " + kind, Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
			if kind == "projects" {
				params := openai.AdminOrganizationProjectListParams{Limit: openai.Int(limit), IncludeArchived: openai.Bool(archived)}
				if after != "" {
					params.After = openai.String(after)
				}
				page, err := service.Projects.List(cmd.Context(), params)
				if err != nil {
					return orgError(err)
				}
				return printOrgPage(cmd, app.output, page, [3]string{"ID", "STATUS", "NAME"}, func(p openai.Project) [3]string { return [3]string{p.ID, p.Status, p.Name} })
			}
			if kind == "spend-alerts" {
				q := openai.AdminOrganizationSpendAlertListParams{Limit: openai.Int(limit)}
				if after != "" {
					q.After = openai.String(after)
				}
				headers := [3]string{"ID", "CURRENCY", "THRESHOLD (CENTS)"}
				if cmd.Flags().Changed("project") {
					if !regexp.MustCompile(`^[a-zA-Z0-9_-]+$`).MatchString(project) {
						return errors.New("invalid project ID")
					}
					p, err := service.Projects.SpendAlerts.List(cmd.Context(), project, openai.AdminOrganizationProjectSpendAlertListParams{Limit: q.Limit, After: q.After})
					if err != nil {
						return orgError(err)
					}
					if p == nil {
						return errors.New("missing spend alerts")
					}
					for _, a := range p.Data {
						if !a.JSON.ThresholdAmount.Valid() {
							return errors.New("missing threshold")
						}
					}
					return printOrgPage(cmd, app.output, p, headers, func(a openai.ProjectSpendAlert) [3]string {
						return [3]string{a.ID, string(a.Currency), strconv.FormatInt(a.ThresholdAmount, 10)}
					})
				}
				p, err := service.SpendAlerts.List(cmd.Context(), q)
				if err != nil {
					return orgError(err)
				}
				if p == nil {
					return errors.New("missing spend alerts")
				}
				for _, a := range p.Data {
					if !a.JSON.ThresholdAmount.Valid() {
						return errors.New("missing threshold")
					}
				}
				return printOrgPage(cmd, app.output, p, headers, func(a openai.OrganizationSpendAlert) [3]string {
					return [3]string{a.ID, string(a.Currency), strconv.FormatInt(a.ThresholdAmount, 10)}
				})
			}
			if kind == "invites" {
				params := openai.AdminOrganizationInviteListParams{Limit: openai.Int(limit)}
				if after != "" {
					params.After = openai.String(after)
				}
				page, err := service.Invites.List(cmd.Context(), params)
				if err != nil {
					return orgError(err)
				}
				return printOrgPage(cmd, app.output, page, [3]string{"ID", "STATUS", "EMAIL"}, func(i openai.Invite) [3]string { return [3]string{i.ID, string(i.Status), i.Email} })
			}
			if kind == "identity-providers" {
				params := openai.AdminOrganizationWorkloadIdentityProviderListParams{Limit: openai.Int(limit)}
				if after != "" {
					params.After = openai.String(after)
				}
				page, err := service.WorkloadIdentityProviders.List(cmd.Context(), params)
				if err != nil {
					return orgError(err)
				}
				if page == nil || !page.JSON.Data.Valid() || page.HasMore && len(page.Data) == 0 {
					return errors.New("invalid identity provider page")
				}
				last := ""
				if len(page.Data) > 0 {
					last = page.Data[len(page.Data)-1].ID
				}
				if page.HasMore && (last == "" || last == after) {
					return errors.New("missing identity provider continuation")
				}
				if app.output == "json" {
					return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(page.RawJSON()))
				}
				return printOrgRows(cmd, page.Data, page.HasMore, last, [3]string{"ID", "ENABLED", "ISSUER"}, func(p openai.WorkloadIdentityProvider) [3]string {
					return [3]string{p.ID, strconv.FormatBool(p.Enabled), p.Issuer}
				})
			}
			if cmd.Flags().Changed("project") {
				if !regexp.MustCompile(`^[a-zA-Z0-9_-]+$`).MatchString(project) {
					return errors.New("invalid project ID")
				}
				params := openai.AdminOrganizationProjectUserListParams{Limit: openai.Int(limit)}
				if after != "" {
					params.After = openai.String(after)
				}
				page, err := service.Projects.Users.List(cmd.Context(), project, params)
				if err != nil {
					return orgError(err)
				}
				return printOrgPage(cmd, app.output, page, [3]string{"ID", "PROJECT ROLE", "EMAIL"}, func(u openai.ProjectUser) [3]string { return [3]string{u.ID, u.Role, u.Email} })
			}
			params := openai.AdminOrganizationUserListParams{Limit: openai.Int(limit)}
			if after != "" {
				params.After = openai.String(after)
			}
			page, err := service.Users.List(cmd.Context(), params)
			if err != nil {
				return orgError(err)
			}
			return printOrgPage(cmd, app.output, page, [3]string{"ID", "ROLE", "EMAIL"}, func(u openai.OrganizationUser) [3]string { return [3]string{u.ID, u.Role, u.Email} })
		}}
		list.Flags().Int64Var(&limit, "limit", 20, "Page size (1–100)")
		list.Flags().StringVar(&after, "after", "", "Resume after this object ID")
		if kind == "projects" {
			list.Flags().BoolVar(&archived, "include-archived", false, "Include archived projects")
		}
		if kind == "spend-alerts" {
			list.Flags().StringVar(&project, "project", "", "List spend alerts for a project")
		}
		if kind == "users" {
			list.Flags().StringVar(&project, "project", "", "List users and roles within this project")
		}
		group.AddCommand(list)
		org.AddCommand(group)
	}
	addBillingCommands(org, app, &service)
	return org
}

func orgError(err error) error {
	var api *openai.Error
	if errors.As(err, &api) {
		return fmt.Errorf("organization request failed (HTTP %d). Check the admin key and permissions", api.StatusCode)
	}
	return errors.New("organization request failed. Check connectivity and timeout")
}

func printOrgPage[T any](cmd *cobra.Command, format string, page *pagination.ConversationCursorPage[T], headers [3]string, row func(T) [3]string) error {
	if page == nil || !page.JSON.Data.Valid() {
		return errors.New("invalid organization list response")
	}
	if format == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(page.RawJSON()))
	}
	return printOrgRows(cmd, page.Data, page.HasMore, page.LastID, headers, row)
}
func printOrgRows[T any](cmd *cobra.Command, data []T, more bool, last string, headers [3]string, row func(T) [3]string) error {
	w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
	fmt.Fprintln(w, strings.Join(headers[:], "\t"))
	for _, item := range data {
		cells := row(item)
		if _, err := fmt.Fprintf(w, "%s\t%s\t%s\n", tableCell(cells[0]), tableCell(cells[1]), tableCell(cells[2])); err != nil {
			return err
		}
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if more {
		_, err := fmt.Fprintf(cmd.ErrOrStderr(), "More results available. Repeat with --after %q\n", last)
		return err
	}
	return nil
}
