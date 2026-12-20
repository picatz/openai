//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"text/tabwriter"

	"github.com/picatz/openai/workspace"
	"github.com/spf13/cobra"
)

func addDirectory(root *cobra.Command, app *application, transport http.RoundTripper, id *string) {
	users := &cobra.Command{Use: "users", Short: "Inspect active workspace users"}
	groups := &cobra.Command{Use: "groups", Short: "Inspect workspace groups and membership"}
	invites := &cobra.Command{Use: "invites", Short: "Inspect workspace invitations"}
	accounts := &cobra.Command{Use: "service-accounts", Short: "Inspect workspace service accounts"}
	root.AddCommand(users, groups, invites, accounts)
	for _, kind := range []string{"users", "groups", "members", "invites", "service-accounts"} {
		var next string
		var limit int
		cmd := &cobra.Command{Use: "list", Short: "List one page of workspace " + kind, Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, args []string) error {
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
			switch kind {
			case "service-accounts":
				page, err := admin.ListServiceAccounts(ctx, limit, next)
				if err != nil {
					return err
				}
				return printDirectory(cmd, app.output, page, []string{"ID", "ENABLED", "NAME"}, func(a workspace.ServiceAccount) []string {
					return []string{a.ID, strconv.FormatBool(*a.Enabled), a.Name}
				})
			case "invites":
				page, err := admin.ListInvites(ctx, limit, next)
				if err != nil {
					return err
				}
				return printDirectory(cmd, app.output, page, []string{"ID", "STATUS", "ROLE", "SEAT", "EMAIL"}, func(i workspace.Invite) []string { return []string{i.ID, i.Status, i.Role, i.SeatType, i.Email} })
			case "users":
				page, err := admin.ListUsers(ctx, limit, next)
				if err != nil {
					return err
				}
				return printDirectory(cmd, app.output, page, []string{"ID", "ROLE", "SEAT", "EMAIL"}, func(u workspace.User) []string { return []string{u.ID, u.Role, u.SeatType, u.Email} })
			case "groups":
				page, err := admin.ListGroups(ctx, limit, next)
				if err != nil {
					return err
				}
				return printDirectory(cmd, app.output, page, []string{"ID", "SOURCE", "MEMBERS", "NAME"}, func(g workspace.Group) []string { return []string{g.ID, g.Source, strconv.Itoa(g.MemberCount), g.Name} })
			default:
				page, err := admin.ListMembers(ctx, args[0], limit, next)
				if err != nil {
					return err
				}
				return printDirectory(cmd, app.output, page, []string{"ID", "STATUS", "GROUP ROLE", "WORKSPACE ROLE", "EMAIL"}, func(m workspace.Member) []string { return []string{m.ID, m.Status, m.GroupRole, m.Role, m.Email} })
			}
		}}
		cmd.Flags().IntVar(&limit, "limit", 20, "Page size (1–100)")
		cmd.Flags().StringVar(&next, "page", "", "Continuation from the previous page")
		if kind == "members" {
			cmd.Use = "members <group-id>"
			cmd.Args = cobra.ExactArgs(1)
		}
		if kind == "service-accounts" {
			accounts.AddCommand(cmd)
		} else if kind == "users" {
			users.AddCommand(cmd)
		} else if kind == "invites" {
			invites.AddCommand(cmd)
		} else {
			groups.AddCommand(cmd)
		}
	}
}

func printDirectory[T any](cmd *cobra.Command, format string, page workspace.DirectoryPage[T], header []string, row func(T) []string) error {
	if format == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(page)
	}
	w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
	printRow := func(fields []string) {
		for i, v := range fields {
			if i > 0 {
				fmt.Fprint(w, "\t")
			}
			fmt.Fprint(w, tableCell(v))
		}
		fmt.Fprintln(w)
	}
	printRow(header)
	for _, item := range page.Data {
		printRow(row(item))
	}
	if err := w.Flush(); err != nil {
		return err
	}
	if page.HasMore {
		_, err := fmt.Fprintf(cmd.ErrOrStderr(), "Continue with --page %q\n", page.Next)
		return err
	}
	return nil
}
