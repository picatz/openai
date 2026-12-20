//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/spf13/cobra"
)

func (app *application) pruneRuns() *cobra.Command {
	var before string
	var apply bool
	cmd := &cobra.Command{Use: "prune [name]", Short: "Preview removal of finished run logs before a timestamp", Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			cutoff, err := time.Parse(time.RFC3339, before)
			if err != nil {
				return errors.New("--before requires an RFC3339 timestamp")
			}
			name := ""
			if len(args) > 0 {
				name = args[0]
				if name == "" {
					return errors.New("empty Dot filter")
				}
			}
			q, err := app.runQueue()
			if err != nil {
				return err
			}
			ids, err := q.Prune(cmd.Context(), name, cutoff, apply)
			if err != nil {
				return err
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"applied": apply, "ids": ids, "count": len(ids)})
			}
			out := cmd.OutOrStdout()
			for _, id := range ids {
				if _, err := fmt.Fprintln(out, id); err != nil {
					return err
				}
			}
			if !apply {
				_, err = fmt.Fprintf(cmd.ErrOrStderr(), "Preview: %d run(s). Repeat with --apply to remove their prompts, replies and metadata.\n", len(ids))
			}
			return err
		}}
	cmd.Flags().StringVar(&before, "before", "", "Only runs finished before this RFC3339 timestamp")
	cmd.MarkFlagRequired("before")
	cmd.Flags().BoolVar(&apply, "apply", false, "Permanently remove selected local run logs")
	return cmd
}
