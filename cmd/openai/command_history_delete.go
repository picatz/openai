package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) deleteHistory(dot, file bool, open func() (dotStore, error)) *cobra.Command {
	var apply bool
	var revision int
	var created string
	target := "<id>"
	if dot {
		target = "<name>"
	}
	count := 1
	short := "Preview or remove one local transcript and its files, leaving run history intact"
	if file {
		count = 2
		target += " <file>"
		short = "Preview or remove one saved text file"
	}
	cmd := &cobra.Command{Use: "delete " + target, Short: short, Args: cobra.ExactArgs(count),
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
			label := s.ID
			files := len(s.Files)
			if file {
				if _, ok := s.Files[args[1]]; !ok {
					return errors.New("unknown local file")
				}
				label += "/" + args[1]
			}
			reviewed := s.Revision
			if apply {
				if file {
					delete(s.Files, args[1])
					err = store.Save(&s)
				} else {
					err = store.Delete(s)
				}
				if err != nil {
					return err
				}
			}
			if app.output == "json" {
				result := map[string]any{"id": s.ID, "revision": reviewed, "created": stamp, "deleted": apply}
				if file {
					result["file"] = args[1]
				} else {
					result["files"] = files
					result["messages"] = len(s.Messages)
				}
				return json.NewEncoder(cmd.OutOrStdout()).Encode(result)
			}
			if apply {
				_, err = fmt.Fprintln(cmd.OutOrStdout(), "Deleted", label)
			} else {
				confirm := fmt.Sprintf("--apply --if-revision %d", s.Revision)
				if dot {
					confirm += " --if-created " + stamp
				}
				if !file {
					label += fmt.Sprintf(" (%d messages, %d files)", len(s.Messages), files)
				}
				_, err = fmt.Fprintf(cmd.OutOrStdout(), "Preview deletion of %s. Repeat with %s\n", label, confirm)
			}
			return err
		}}
	cmd.Flags().BoolVar(&apply, "apply", false, "Apply the previewed deletion")
	cmd.Flags().IntVar(&revision, "if-revision", 0, "Require a specific revision")
	if dot {
		cmd.Flags().StringVar(&created, "if-created", "", "Require the exact creation timestamp from the preview")
	}
	return cmd
}
