//go:build !wasm

package main

import (
	"encoding/json"
	"fmt"
	"os"

	"github.com/picatz/openai/internal/chatgpt"
	"github.com/spf13/cobra"
)

func newAuthCommand() *cobra.Command {
	var dir string
	auth := &cobra.Command{
		Use:   "auth",
		Short: "Manage ChatGPT sign-in and exchange workload identities",
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			for _, name := range []string{"base-url", "model", "web-search", "timeout", "stream", "session", "history-dir", "legacy", "temporary"} {
				if cmd.Flags().Changed(name) {
					return fmt.Errorf("--%s is not supported by auth", name)
				}
			}
			format, _ := cmd.Flags().GetString("output")
			if format != "text" && !((cmd.Name() == "status" || cmd.Name() == "models") && format == "json") {
				return fmt.Errorf("unsupported auth output format %q", format)
			}
			if cmd.Name() == "workload-token" {
				return nil
			}
			var err error
			dir, err = chatgpt.Directory()
			return err
		},
	}
	login := &cobra.Command{
		Use: "login [name]", Short: "Continue with ChatGPT in a browser on this computer (default account name: default)",
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			name := accountName(args)
			if err := chatgpt.Login(cmd.Context(), dir, name, cmd.ErrOrStderr()); err != nil {
				return err
			}
			_, err := fmt.Fprintf(cmd.OutOrStdout(), "Signed in to ChatGPT as %s.\n", name)
			return err
		},
	}
	logout := &cobra.Command{
		Use: "logout [name]", Short: "Revoke and clear this account's tokens, keeping its registration",
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return chatgpt.Logout(cmd.Context(), dir, accountName(args))
		},
	}
	status := &cobra.Command{
		Use: "status", Short: "Show local registration status and API key presence without contacting a server",
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			accounts, err := chatgpt.List(dir)
			if err != nil {
				return err
			}
			key := os.Getenv("OPENAI_API_KEY") != ""
			if format, _ := cmd.Flags().GetString("output"); format == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"chatgpt": accounts, "api_key_set": key})
			}
			w := cmd.OutOrStdout()
			if len(accounts) == 0 {
				fmt.Fprintln(w, "ChatGPT: no accounts. Run openai auth login to sign in.")
			}
			for _, a := range accounts {
				fmt.Fprintf(w, "ChatGPT %s: signed in=%t, plan access=%t\n", a.Name, a.SignedIn, a.PlanAccess)
			}
			_, err = fmt.Fprintf(w, "OPENAI_API_KEY set: %t (unverified)\n", key)
			return err
		},
	}
	models := &cobra.Command{
		Use: "models [name]", Short: "List models visible to a ChatGPT account", Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			plan, err := chatgpt.Open(dir, accountName(args))
			if err != nil {
				return err
			}
			rows, err := plan.Models(cmd.Context())
			if err != nil {
				return err
			}
			if format, _ := cmd.Flags().GetString("output"); format == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(rows)
			}
			for _, row := range rows {
				if _, err := fmt.Fprintf(cmd.OutOrStdout(), "%s\t%s\n", row.Slug, row.Name); err != nil {
					return err
				}
			}
			return nil
		},
	}
	auth.AddCommand(login, status, logout, models, newWorkloadCommand(nil))
	return auth
}

func accountName(args []string) string {
	if len(args) > 0 {
		return args[0]
	}
	return "default"
}
