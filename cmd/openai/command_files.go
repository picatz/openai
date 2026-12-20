package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) historyFiles(dot bool, open func() (dotStore, error)) *cobra.Command {
	target := "<id>"
	if dot {
		target = "<name>"
	}
	group := &cobra.Command{Use: "files", Short: "Manage local text snapshots without contacting a model"}
	add := &cobra.Command{Use: "add " + target + " <file>", Short: "Save UTF-8 text from stdin under a new label (up to 1 MiB)", Args: cobra.ExactArgs(2)}
	list := &cobra.Command{Use: "list " + target, Short: "List file labels and byte counts", Args: cobra.ExactArgs(1)}
	read := &cobra.Command{Use: "read " + target + " <file>", Short: "Write saved text to stdout", Args: cobra.ExactArgs(2)}
	type metadata struct {
		Name  string `json:"name"`
		Bytes int    `json:"bytes"`
	}
	run := func(cmd *cobra.Command, args []string) error {
		store, err := open()
		if err != nil {
			return err
		}
		s, err := store.Load(args[0])
		if err != nil {
			return err
		}
		if s.Endpoint != app.endpoint() {
			return errors.New("select the original endpoint before accessing local files")
		}
		out := cmd.OutOrStdout()
		if cmd == list {
			rows := make([]metadata, 0, len(s.Files))
			for _, name := range slices.Sorted(maps.Keys(s.Files)) {
				rows = append(rows, metadata{name, len(s.Files[name])})
			}
			if app.output == "json" {
				return json.NewEncoder(out).Encode(rows)
			}
			for _, row := range rows {
				if _, err := fmt.Fprintf(out, "%s\t%d\n", row.Name, row.Bytes); err != nil {
					return err
				}
			}
			return nil
		}
		name := args[1]
		text, ok := s.Files[name]
		if cmd == read {
			if !ok {
				return errors.New("unknown local file")
			}
			if app.output == "json" {
				return json.NewEncoder(out).Encode(map[string]string{"name": name, "text": text})
			}
			_, err = io.WriteString(out, text)
			return err
		}
		if ok {
			return errors.New("file already exists; use a different label")
		}
		text, err = readBoundedText(cmd.Context(), io.LimitReader(cmd.InOrStdin(), conversation.MaxFileBytes+1))
		if err != nil {
			return err
		}
		if s.Files == nil {
			s.Files = make(map[string]string)
		}
		s.Files[name] = text
		if err := store.Save(&s); err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(out).Encode(metadata{name, len(text)})
		}
		_, err = fmt.Fprintln(out, name)
		return err
	}
	add.RunE, read.RunE, list.RunE = run, run, run
	for _, cmd := range []*cobra.Command{add, read, list, app.deleteHistory(dot, true, open)} {
		cmd.PreRunE = func(cmd *cobra.Command, _ []string) error {
			for _, flag := range []string{"session", "temporary", "legacy", "stream", "web-search", "model"} {
				if cmd.Flags().Changed(flag) {
					return fmt.Errorf("--%s is unsupported for local files", flag)
				}
			}
			return nil
		}
		group.AddCommand(cmd)
	}
	return group
}
