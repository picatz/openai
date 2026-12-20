package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) deleteHistory(dot bool, open func() (dotStore, error)) *cobra.Command {
	var apply bool
	var revision int
	var created string
	target := "<id>"
	if dot {
		target = "<name>"
	}
	cmd := &cobra.Command{Use: "delete " + target, Short: "Preview or remove one local transcript, leaving run history intact", Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if apply && (!cmd.Flags().Changed("if-revision") || dot && !cmd.Flags().Changed("if-created")) {
				return errors.New("preview deletion first and repeat with the displayed confirmation flags")
			}
			store, err := open()
			if err != nil {
				return err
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
			stamp := s.Created.UTC().Format(time.RFC3339Nano)
			if dot && cmd.Flags().Changed("if-created") && created != stamp {
				return conversation.ErrConflict
			}
			if apply {
				if err := store.Delete(s); err != nil {
					return err
				}
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"id": s.ID, "revision": s.Revision, "created": stamp, "messages": len(s.Messages), "deleted": apply})
			}
			if apply {
				_, err = fmt.Fprintln(cmd.OutOrStdout(), "Deleted", s.ID)
			} else {
				confirm := fmt.Sprintf("--apply --if-revision %d", s.Revision)
				if dot {
					confirm += " --if-created " + stamp
				}
				_, err = fmt.Fprintf(cmd.OutOrStdout(), "Preview deletion of %s (%d messages). Repeat with %s\n", s.ID, len(s.Messages), confirm)
			}
			return err
		}}
	cmd.Flags().BoolVar(&apply, "apply", false, "Delete the local transcript")
	cmd.Flags().IntVar(&revision, "if-revision", 0, "Require a specific revision")
	if dot {
		cmd.Flags().StringVar(&created, "if-created", "", "Require the exact creation timestamp from the preview")
	}
	return cmd
}
