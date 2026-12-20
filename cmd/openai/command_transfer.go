package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"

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
	var file string
	if runtime.GOARCH != "wasm" {
		export.Flags().StringVar(&file, "file", "-", "New transcript file, or - for stdout")
	}
	restore := &cobra.Command{Use: usage, Short: "Create a fresh conversation from trusted transcript JSON on stdin", Args: cobra.ExactArgs(count)}
	for _, cmd := range []*cobra.Command{export, restore} {
		cmd.Flags().Bool("include-files", false, "Transfer local text snapshots with this transcript")
	}
	run := func(cmd *cobra.Command, args []string) error {
		for _, f := range []string{"session", "temporary", "legacy", "stream", "web-search", "model"} {
			if cmd.Flags().Changed(f) {
				return fmt.Errorf("--%s is unsupported for transcript transfers", f)
			}
		}
		includeFiles, _ := cmd.Flags().GetBool("include-files")
		store, err := open()
		if err != nil {
			return err
		}
		if cmd == export {
			s, err := store.Load(args[0])
			if err != nil {
				return err
			}
			if runtime.GOARCH != "wasm" && file != "-" {
				if file == "" {
					return errors.New("--file requires a new file path or -")
				}
				return writeNewFile(file, func(w io.Writer) error { return json.NewEncoder(w).Encode(s.Transcript(includeFiles)) })
			}
			return json.NewEncoder(cmd.OutOrStdout()).Encode(s.Transcript(includeFiles))
		}
		s, err := conversation.Import(cmd.InOrStdin(), app.endpoint(), includeFiles)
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
	if runtime.GOARCH != "wasm" {
		parent.AddCommand(app.backupCommand(open))
	}
	parent.AddCommand(export, restore, app.deleteHistory(named, false, open), app.historyFiles(named, open))
}

// Publish only a complete file. A hard link fails if another process
// creates the destination while the temporary file is being written.
func writeNewFile(path string, write func(io.Writer) error) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".openai-transfer-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = write(f)
	if err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	if err := os.Link(f.Name(), path); err != nil {
		return fmt.Errorf("save file without replacing existing data: %w", err)
	}
	return nil
}
