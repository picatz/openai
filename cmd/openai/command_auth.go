package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"time"

	"github.com/spf13/cobra"
)

func newAuthCommand() *cobra.Command {
	auth := &cobra.Command{
		Use: "auth", Short: "Sign in to Codex or check available credentials",
		Long: `Codex manages its own ChatGPT sign-in. API commands including Live and
Decisions use OPENAI_API_KEY separately and may incur API charges.`,
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			// Authentication is independent of HTTP client and endpoint configuration.
			for _, name := range []string{"model", "base-url", "legacy", "session", "temporary", "stream", "web-search", "history-dir", "timeout"} {
				if cmd.Flags().Changed(name) {
					return fmt.Errorf("--%s is not supported by auth", name)
				}
			}
			format, _ := cmd.Flags().GetString("output")
			if format != "text" && !(format == "json" && cmd.Name() == "status") {
				return fmt.Errorf("auth %s does not support output format %q", cmd.Name(), format)
			}
			return nil
		},
	}
	var device bool
	login := &cobra.Command{Use: "login", Short: "Sign in with ChatGPT through the installed Codex CLI", Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			args := []string{"login"}
			if device {
				args = append(args, "--device-auth")
			}
			return runCodexAuth(cmd, args...)
		}}
	login.Flags().BoolVar(&device, "device-auth", false, "Use a device code for sign-in on another device")
	auth.AddCommand(login, &cobra.Command{
		Use:   "logout",
		Short: "Sign out of the installed Codex CLI (also affects standalone Codex)",
		Args:  cobra.NoArgs,
		RunE:  func(cmd *cobra.Command, _ []string) error { return runCodexAuth(cmd, "logout") }},
		&cobra.Command{
			Use:   "status",
			Short: "Check Codex login and API key presence without making an API request",
			Args:  cobra.NoArgs,
			RunE:  authStatus,
		})
	return auth
}

func runCodexAuth(cmd *cobra.Command, args ...string) error {
	child := exec.CommandContext(cmd.Context(), "codex", args...)
	child.WaitDelay = 2 * time.Second
	child.Stdout, child.Stderr = cmd.OutOrStdout(), cmd.ErrOrStderr()
	err := child.Run()
	if cmd.Context().Err() != nil {
		return cmd.Context().Err()
	}
	if errors.Is(err, exec.ErrNotFound) {
		return fmt.Errorf("install the Codex CLI and put codex on PATH to use auth %s", args[0])
	}
	if err != nil {
		return fmt.Errorf("codex %s: %w", args[0], err)
	}
	return nil
}

func authStatus(cmd *cobra.Command, _ []string) error {
	// Codex status can print a partial key. Report only the exit status.
	child := exec.CommandContext(cmd.Context(), "codex", "login", "status")
	status := "unavailable"
	err := child.Run()
	switch {
	case cmd.Context().Err() != nil:
		return cmd.Context().Err()
	case err == nil:
		status = "signed in"
	case errors.Is(err, exec.ErrNotFound):
		status = "not installed"
	case child.ProcessState != nil && child.ProcessState.ExitCode() == 1:
		status = "not signed in or unavailable"
	}
	key := os.Getenv("OPENAI_API_KEY") != ""
	format, _ := cmd.Flags().GetString("output")
	if format == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"codex": status, "api_key_set": key})
	}
	keyStatus := "not set"
	if key {
		keyStatus = "set (unverified)"
	}
	_, err = fmt.Fprintf(cmd.OutOrStdout(), "Codex: %s\nOPENAI_API_KEY: %s\n", status, keyStatus)
	return err
}
