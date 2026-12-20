package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"runtime"
	"slices"

	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/toolcall"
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
	answer := &cobra.Command{Use: "answer " + target + " <label>", Short: "Answer a read_file call from stdin using only the authorized label", Args: cobra.ExactArgs(2)}
	serve := &cobra.Command{Use: "serve " + target + " <label>", Short: "Expose one saved snapshot over MCP stdio until EOF", Args: cobra.ExactArgs(2)}
	var expectedID string
	answer.Flags().StringVar(&expectedID, "call-id", "", "Expected function call ID (required)")
	_ = answer.MarkFlagRequired("call-id")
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
		if cmd == read || cmd == answer || cmd == serve {
			if !ok {
				return errors.New("unknown local file")
			}
			if cmd == serve {
				if cmd.Flags().Changed("output") {
					return errors.New("MCP stdio owns stdout")
				}
				if f, ok := cmd.InOrStdin().(*os.File); ok {
					stop := context.AfterFunc(cmd.Context(), func() { f.Close() })
					defer stop()
				}
				return toolcall.ServeSnapshot(cmd.Context(), cmd.InOrStdin(), out, name, text)
			}
			if cmd == answer {
				raw, err := readBoundedText(cmd.Context(), cmd.InOrStdin())
				if err != nil {
					return err
				}
				result, err := toolcall.ReadFile([]byte(raw), expectedID, name, text)
				if err != nil {
					return err
				}
				_, err = fmt.Fprintln(out, string(result))
				return err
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
	add.RunE, read.RunE, list.RunE, answer.RunE = run, run, run, run
	commands := []*cobra.Command{add, read, list, answer, app.deleteHistory(dot, true, open)}
	if runtime.GOARCH != "wasm" {
		serve.RunE = run
		commands = append(commands, serve)
	}
	for _, cmd := range commands {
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

func attachmentFlag(cmd *cobra.Command) {
	cmd.Flags().StringArray("attach", nil, "Include a saved text file in the user message and history (repeatable)")
}

// Select snapshots only from the already-authorized record. File labels are
// never opened as paths. Encode both fields as data in a single user message.
func readSessionInput(cmd *cobra.Command, args []string, s conversation.Session) (string, error) {
	if !cmd.Flags().Changed("attach") {
		return readPrompt(cmd.Context(), cmd.InOrStdin(), args)
	}
	if len(args) == 0 {
		return "", errors.New("provide a prompt with --attach or use - to read it from stdin")
	}
	names, err := cmd.Flags().GetStringArray("attach")
	if err != nil {
		return "", err
	}
	files := make(map[string]string)
	for _, name := range names {
		text, ok := s.Files[name]
		if !ok {
			return "", fmt.Errorf("unknown saved file %q", name)
		}
		if _, exists := files[name]; exists {
			return "", fmt.Errorf("duplicate attachment %q", name)
		}
		files[name] = text
	}
	prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
	if err != nil {
		return "", err
	}
	b, err := json.Marshal(struct {
		Prompt string            `json:"prompt"`
		Files  map[string]string `json:"files"`
	}{prompt, files})
	if err != nil {
		return "", err
	}
	if len(b) > maxPromptBytes {
		return "", errors.New("prompt with attachments exceeds 16 MiB")
	}
	return string(b), nil
}
