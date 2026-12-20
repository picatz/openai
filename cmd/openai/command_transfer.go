package main

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) addHistoryCommands(parent *cobra.Command, named bool, open func() (dotStore, error)) {
	target := "<id>"
	usage := "import"
	count := 0
	if named {
		target = "<name>"
		usage += " <new-name>"
		count = 1
	}
	export := &cobra.Command{Use: "export " + target, Short: "Write instructions and transcript as portable JSON", Args: cobra.ExactArgs(1)}
	restore := &cobra.Command{Use: usage, Short: "Create a fresh conversation from trusted transcript JSON on stdin", Args: cobra.ExactArgs(count)}
	run := func(cmd *cobra.Command, args []string) error {
		for _, f := range []string{"session", "temporary", "legacy", "stream", "web-search", "model"} {
			if cmd.Flags().Changed(f) {
				return fmt.Errorf("--%s is unsupported for transcript transfers", f)
			}
		}
		store, err := open()
		if err != nil {
			return err
		}
		if cmd == export {
			s, err := store.Load(args[0])
			if err != nil {
				return err
			}
			return json.NewEncoder(cmd.OutOrStdout()).Encode(s.Transcript())
		}
		s, err := conversation.Import(cmd.InOrStdin(), app.endpoint())
		if err != nil {
			return err
		}
		if app.plan && s.API != conversation.Responses {
			return errors.New("ChatGPT requires a Responses transcript")
		}
		if named {
			s.ID = args[0]
		}
		if err := store.Save(&s); err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]string{"id": s.ID})
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), s.ID)
		return err
	}
	export.RunE = run
	restore.RunE = run
	parent.AddCommand(export, restore, app.deleteHistory(named, open))
}
