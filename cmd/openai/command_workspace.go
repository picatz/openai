//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/picatz/openai/workspace"
	"github.com/spf13/cobra"
)

func newWorkspaceCommand(app *application, transport http.RoundTripper) *cobra.Command {
	root := &cobra.Command{Use: "workspace", Short: "Work with a ChatGPT workspace", PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
		if app.endpoint() != "https://api.openai.com/v1/" || cmd.Flags().Changed("base-url") {
			return errors.New("workspace uses api.chatgpt.com only; remove custom API endpoint settings")
		}
		if app.timeout < 0 {
			return errors.New("timeout must not be negative")
		}
		if app.output != "text" && app.output != "json" {
			return errors.New("output must be text or json")
		}
		for _, name := range []string{"session", "temporary", "legacy", "stream", "web-search", "model", "history-dir"} {
			if cmd.Flags().Changed(name) {
				return fmt.Errorf("--%s is unsupported for workspace", name)
			}
		}
		return nil
	}}
	dots := &cobra.Command{Use: "dots", Short: "Manage personal ChatGPT Dots as a workspace admin"}
	root.AddCommand(dots, newWorkspaceAgentsCommand(app, transport))
	dots.AddCommand(newDotDraftCommand(app))
	var id, page string
	var limit int
	root.PersistentFlags().StringVar(&id, "workspace", os.Getenv("CHATGPT_WORKSPACE_ID"), "ChatGPT workspace UUID (CHATGPT_WORKSPACE_ID)")
	addDirectory(root, app, transport, &id)
	root.AddCommand(newUsageLimitsCommand(app, transport, &id), newWorkspaceUsageCommand(app, transport, &id))
	for _, action := range []string{"list", "get", "pause", "resume"} {
		var apply bool
		write := action == "pause" || action == "resume"
		cmd := &cobra.Command{Use: action + " <dot-id>", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
			if err := workspace.ValidateWorkspace(id); err != nil {
				return err
			}
			if len(args) > 0 {
				if err := workspace.ValidateDot(args[0]); err != nil {
					return err
				}
			}
			out := cmd.OutOrStdout()
			if write && !apply {
				if app.output == "json" {
					return json.NewEncoder(out).Encode(map[string]any{"preview": true, "workspace": id, "dot": args[0], "action": action})
				}
				_, err := fmt.Fprintf(out, "Preview: %s Dot %q in workspace %s. Add --apply to submit.\n", action, args[0], id)
				return err
			}
			key := os.Getenv("CHATGPT_ADMIN_KEY")
			if strings.TrimSpace(key) == "" {
				return errors.New("set CHATGPT_ADMIN_KEY with the required workspace Dot scope")
			}
			admin, err := workspace.NewAdmin(id, key, transport)
			if err != nil {
				return err
			}
			ctx := cmd.Context()
			if app.timeout > 0 {
				var cancel context.CancelFunc
				ctx, cancel = context.WithTimeout(ctx, app.timeout)
				defer cancel()
			}
			var rows []workspace.Dot
			if action == "list" {
				p, err := admin.ListDots(ctx, limit, page)
				if err != nil {
					return err
				}
				if app.output == "json" {
					return json.NewEncoder(out).Encode(p)
				}
				if p.HasMore {
					fmt.Fprintf(cmd.ErrOrStderr(), "More results available. Repeat with --page %q and the same limit.\n", *p.Next)
				}
				rows = p.Data
			} else {
				var d workspace.Dot
				switch action {
				case "get":
					d, err = admin.GetDot(ctx, args[0])
				case "pause":
					d, err = admin.PauseDot(ctx, args[0])
				case "resume":
					d, err = admin.ResumeDot(ctx, args[0])
				}
				if err != nil {
					return err
				}
				if app.output == "json" {
					return json.NewEncoder(out).Encode(d)
				}
				rows = []workspace.Dot{d}
			}
			w := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "ID\tSTATUS\tOWNERS\tNAME")
			for _, d := range rows {
				status := "unknown"
				if d.Status != nil {
					status = tableCell(*d.Status)
				}
				var owners []string
				for _, owner := range d.Owners {
					owners = append(owners, tableCell(owner.ID))
				}
				if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", tableCell(d.ID), status, strings.Join(owners, ","), tableCell(d.DisplayName)); err != nil {
					return err
				}
			}
			return w.Flush()
		}}
		switch action {
		case "list":
			cmd.Use = "list"
			cmd.Short = "List one page of personal Dots"
			cmd.Args = cobra.NoArgs
			cmd.Flags().IntVar(&limit, "limit", 20, "Page size (1–25)")
			cmd.Flags().StringVar(&page, "page", "", "Cursor from the previous page")
		case "get":
			cmd.Short = "Inspect a personal Dot by full or short ID"
		case "pause":
			cmd.Short = "Preview an administrator hold on a Dot"
		case "resume":
			cmd.Short = "Preview releasing an administrator hold"
		}
		if write {
			cmd.Flags().BoolVar(&apply, "apply", false, "Send this change to ChatGPT")
		}
		dots.AddCommand(cmd)
	}
	return root
}

func newUsageLimitsCommand(app *application, transport http.RoundTripper, id *string) *cobra.Command {
	var user string
	command := &cobra.Command{Use: "limits", Short: "Show default caps or one user’s monthly usage and effective limit", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		admin, err := workspace.NewAdmin(*id, os.Getenv("CHATGPT_ADMIN_KEY"), transport)
		if err != nil {
			return err
		}
		ctx := cmd.Context()
		if app.timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, app.timeout)
			defer cancel()
		}
		if cmd.Flags().Changed("user") {
			u, err := admin.MonthlyUsage(ctx, user)
			if err != nil {
				return err
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(u)
			}
			usage := "unavailable"
			if u.Amount != nil {
				usage = u.Amount.Amount.String() + " " + u.Amount.Unit
			} else if u.Usage != nil {
				usage = u.Usage.String() + " " + u.Unit
			}
			limit := "unavailable"
			if u.Effective != nil {
				limit = formatUsageLimit(*u.Effective)
			}
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "Month to date\t%s\nEffective cap\t%s\n", usage, limit)
			return err
		}
		limits, err := admin.UsageLimits(ctx)
		if err != nil {
			return err
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			return json.NewEncoder(out).Encode(limits)
		}
		if len(limits.Default) == 0 {
			_, err = fmt.Fprintln(out, "No default reported")
			return err
		}
		for _, l := range limits.Default {
			_, err = fmt.Fprintln(out, formatUsageLimit(l))
			if err != nil {
				return err
			}
		}
		return nil
	}}
	command.Flags().StringVar(&user, "user", "", "Show this ChatGPT user ID's current usage and cap")
	return command
}

func formatUsageLimit(l workspace.UsageLimit) string {
	value := "unlimited"
	if l.Amount != nil {
		value = l.Amount.Amount + " " + l.Amount.Unit
	} else if l.Credits != nil {
		value = fmt.Sprintf("%d credit", *l.Credits)
	}
	if l.ExpiresAt != nil {
		value += " (expires " + l.ExpiresAt.UTC().Format(time.RFC3339) + ")"
	}
	return value
}

func newWorkspaceUsageCommand(app *application, transport http.RoundTripper, id *string) *cobra.Command {
	var from, until, page string
	cmd := &cobra.Command{Use: "usage", Short: "Daily ChatGPT and Codex activity across the workspace", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		start, err := time.Parse(time.DateOnly, from)
		if err != nil {
			return errors.New("expected --from YYYY-MM-DD")
		}
		end, err := time.Parse(time.DateOnly, until)
		if err != nil {
			return errors.New("expected --until YYYY-MM-DD")
		}
		admin, err := workspace.NewAdmin(*id, os.Getenv("CHATGPT_ADMIN_KEY"), transport)
		if err != nil {
			return err
		}
		ctx := cmd.Context()
		if app.timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, app.timeout)
			defer cancel()
		}
		result, err := admin.Usage(ctx, start, end, page)
		if err != nil {
			return err
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			return json.NewEncoder(out).Encode(result)
		}
		for _, day := range result.Data {
			for _, c := range day.Clients {
				if _, err := fmt.Fprintf(out, "%s\t%s\t%d\t%d\n", time.Unix(day.StartTime, 0).UTC().Format(time.DateOnly), tableCell(c.ClientID), *c.Chats, *c.Messages); err != nil {
					return err
				}
			}
		}
		if result.HasMore {
			_, err = fmt.Fprintf(cmd.ErrOrStderr(), "More usage available. Repeat with --page %q\n", result.NextPage)
		}
		return err
	}}
	cmd.Flags().StringVar(&from, "from", "", "First UTC day (YYYY-MM-DD)")
	cmd.Flags().StringVar(&until, "until", "", "Exclusive UTC end date (YYYY-MM-DD)")
	cmd.Flags().StringVar(&page, "page", "", "Continuation token from next_page")
	return cmd
}
