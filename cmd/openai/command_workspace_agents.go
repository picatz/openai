//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"

	"github.com/picatz/openai/workspace"
	"github.com/spf13/cobra"
)

func newWorkspaceAgentsCommand(app *application, transport http.RoundTripper) *cobra.Command {
	root := &cobra.Command{Use: "agents", Short: "Run published Workspace Agents with AGENT_ACCESS_TOKEN"}
	var input workspace.TriggerRequest
	var apply bool
	trigger := &cobra.Command{Use: "trigger <trigger-id> [prompt]", Short: "Preview or submit a published agent run", Args: cobra.MinimumNArgs(1)}
	status := &cobra.Command{Use: "status <trigger-id> <run-id>", Short: "Check a published agent run", Args: cobra.ExactArgs(2)}
	wait := &cobra.Command{Use: "wait <trigger-id> <run-id>", Short: "Wait for completion or intervention within --timeout", Args: cobra.ExactArgs(2)}
	trigger.Flags().BoolVar(&apply, "apply", false, "Submit the run")
	trigger.Flags().StringVar(&input.ConversationKey, "conversation-key", "", "Continue a conversation for this key")
	trigger.Flags().StringVar(&input.IdempotencyKey, "idempotency-key", "", "Stable key for retries of one event")
	run := func(cmd *cobra.Command, args []string) error {
		ctx := cmd.Context()
		if app.timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, app.timeout)
			defer cancel()
		}
		out := cmd.OutOrStdout()
		if cmd.Flags().Changed("workspace") {
			return errors.New("published agents use a trigger ID instead of --workspace")
		}
		if cmd == trigger {
			if _, _, tty := terminalFiles(cmd); tty && len(args) == 1 {
				return errors.New("include a prompt or pipe it on stdin")
			}
			prompt, err := readPrompt(ctx, cmd.InOrStdin(), args[1:])
			if err != nil {
				return err
			}
			input.Input = prompt
			if err := input.Validate(args[0]); err != nil {
				return err
			}
			if !apply {
				if app.output == "json" {
					return json.NewEncoder(out).Encode(map[string]any{"preview": true, "api_trigger_id": args[0], "input_bytes": len(prompt), "conversation_key_set": input.ConversationKey != "", "idempotency_key_set": input.IdempotencyKey != ""})
				}
				_, err := fmt.Fprintf(out, "Preview: send %d bytes to %s. Add --apply to start the run.\n", len(prompt), args[0])
				return err
			}
		}
		client, err := workspace.NewAgents(os.Getenv("AGENT_ACCESS_TOKEN"), transport)
		if err != nil {
			return errors.New("set AGENT_ACCESS_TOKEN for this published agent")
		}
		if cmd == trigger {
			result, err := client.Trigger(ctx, args[0], input)
			if err != nil {
				return fmt.Errorf("could not confirm submission (check ChatGPT before retrying): %w", err)
			}
			if app.output == "json" {
				return json.NewEncoder(out).Encode(result)
			}
			_, err = fmt.Fprintln(out, result.ID, tableCell(result.ConversationURL))
			return err
		}
		read := client.Status
		if cmd == wait {
			if app.timeout == 0 {
				return errors.New("wait requires a positive --timeout")
			}
			read = client.Wait
		}
		result, err := read(ctx, args[0], args[1])
		if err != nil {
			return err
		}
		if err := printAgentRun(cmd, app.output, result); err != nil {
			return err
		}
		if cmd == wait && result.Status != "completed" {
			return errors.New("agent run did not complete successfully; check the returned status")
		}
		return nil
	}
	wait.RunE = run
	trigger.RunE = run
	status.RunE = run
	root.AddCommand(trigger, status, wait)
	return root
}

func printAgentRun(cmd *cobra.Command, format string, result workspace.Run) error {
	out := cmd.OutOrStdout()
	if format == "json" {
		return json.NewEncoder(out).Encode(result)
	}
	fields := []any{result.ID, tableCell(result.Status)}
	if result.Error != nil {
		fields = append(fields, tableCell(result.Error.Code))
	}
	if result.ConversationURL != "" {
		fields = append(fields, tableCell(result.ConversationURL))
	}
	_, err := fmt.Fprintln(out, fields...)
	return err
}
