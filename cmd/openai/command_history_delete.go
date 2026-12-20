//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) deleteHistory(dot bool) *cobra.Command {
	var apply bool
	var revision int
	target := "<id>"
	if dot {
		target = "<name>"
	}
	cmd := &cobra.Command{Use: "delete " + target, Short: "Preview or remove one local transcript, leaving run history intact", Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if app.historyDir == "" {
				return errors.New("missing history directory")
			}
			store := &conversation.Store{Dir: app.historyDir}
			if dot {
				store = conversation.NamedStore(filepath.Join(app.historyDir, "dots"))
			}
			s, err := store.Load(args[0])
			if err != nil {
				return err
			}
			if s.Endpoint != app.endpoint() {
				return errors.New("select the original endpoint before deleting")
			}
			if cmd.Flags().Changed("if-revision") && s.Revision != revision {
				return conversation.ErrConflict
			}
			if apply {
				if err := store.Delete(s); err != nil {
					return err
				}
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"id": s.ID, "revision": s.Revision, "messages": len(s.Messages), "deleted": apply})
			}
			if apply {
				_, err = fmt.Fprintln(cmd.OutOrStdout(), "Deleted", s.ID)
			} else {
				_, err = fmt.Fprintf(cmd.OutOrStdout(), "Preview: delete %s (%d messages). Repeat with --apply --if-revision %d.\n", s.ID, len(s.Messages), s.Revision)
			}
			return err
		}}
	cmd.Flags().BoolVar(&apply, "apply", false, "Delete the local transcript")
	cmd.Flags().IntVar(&revision, "if-revision", 0, "Require a specific revision")
	return cmd
}
