//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"unicode"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

type dotSummary struct {
	Name     string           `json:"name"`
	API      conversation.API `json:"api"`
	Model    string           `json:"model"`
	Endpoint string           `json:"endpoint"`
}

func describeDot(s conversation.Session) dotSummary {
	return dotSummary{s.ID, s.API, s.Model, s.Endpoint}
}

func newDotsCommand(app *application) *cobra.Command {
	dots := &cobra.Command{Use: "dots", Short: "Keep named conversations with their own instructions and history"}
	var api, instructions string
	var store *conversation.Store
	prepare := func(cmd *cobra.Command, _ []string) error {
		if app.historyDir == "" {
			return errors.New("cannot find a history directory; use --history-dir")
		}
		for _, name := range []string{"session", "legacy", "temporary"} {
			if cmd.Flags().Changed(name) {
				return fmt.Errorf("--%s is not supported by dots", name)
			}
		}
		store = conversation.NamedStore(filepath.Join(app.historyDir, "dots"))
		return nil
	}
	create := &cobra.Command{
		Use: "create <name>", Short: "Create a Dot locally without contacting the endpoint", Args: cobra.ExactArgs(1), PreRunE: prepare,
		RunE: func(cmd *cobra.Command, args []string) error {
			protocol := conversation.API(api)
			if protocol != conversation.Responses && protocol != conversation.Chat {
				return fmt.Errorf("--api must be responses or chat")
			}
			if strings.TrimSpace(app.model) == "" {
				return errors.New("model must not be blank")
			}
			s := conversation.New(protocol, app.endpoint(), app.model)
			s.ID = args[0]
			if instructions != "" {
				s.Messages = []conversation.Message{{Role: "system", Content: instructions}}
			}
			if err := store.Save(&s); err != nil {
				if errors.Is(err, conversation.ErrConflict) {
					return fmt.Errorf("Dot %q already exists", s.ID)
				}
				return err
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(describeDot(s))
			}
			_, err := fmt.Fprintln(cmd.OutOrStdout(), s.ID)
			return err
		},
	}
	create.Flags().StringVar(&api, "api", "responses", "API protocol (responses or chat)")
	create.Flags().StringVar(&instructions, "instructions", "", "System instructions saved with this Dot")
	list := &cobra.Command{
		Use: "list", Short: "List Dots without showing conversation content", Args: cobra.NoArgs, PreRunE: prepare,
		RunE: func(cmd *cobra.Command, _ []string) error {
			sessions, err := store.List()
			if err != nil {
				return err
			}
			rows := make([]dotSummary, 0, len(sessions))
			for _, s := range sessions {
				rows = append(rows, describeDot(s))
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(rows)
			}
			printable := func(value string) string {
				return strings.Map(func(r rune) rune {
					if unicode.IsPrint(r) {
						return r
					}
					return '�'
				}, value)
			}
			w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "NAME\tAPI\tMODEL\tENDPOINT")
			for _, r := range rows {
				if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", r.Name, r.API, printable(r.Model), printable(r.Endpoint)); err != nil {
					return err
				}
			}
			return w.Flush()
		},
	}
	chat := &cobra.Command{
		Use: "chat <name> [prompt]", Short: "Resume a Dot interactively, with a prompt, or from stdin", Args: cobra.MinimumNArgs(1), PreRunE: prepare,
		RunE: func(cmd *cobra.Command, args []string) error {
			s, err := app.loadDot(cmd, store, args[0])
			if err != nil {
				return err
			}
			if _, _, tty := terminalFiles(cmd); tty && len(args) == 1 && app.output == "text" {
				return app.openTerminalSession(cmd, s, store, true)
			}
			prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args[1:])
			if err != nil {
				return err
			}
			return app.sendSessionPrompt(cmd, s, store, prompt)
		},
	}
	dots.AddCommand(create, list, chat)
	for _, c := range app.runCommands() {
		c.PreRunE = prepare
		dots.AddCommand(c)
	}
	return dots
}

func (app *application) loadDot(cmd *cobra.Command, store *conversation.Store, name string) (conversation.Session, error) {
	s, err := store.Load(name)
	if errors.Is(err, os.ErrNotExist) {
		return conversation.Session{}, fmt.Errorf("unknown Dot %q; create it with openai dots create", name)
	}
	if err != nil {
		return conversation.Session{}, err
	}
	// Never let a history file select where credentials or private turns go.
	if s.Endpoint != app.endpoint() {
		return conversation.Session{}, fmt.Errorf("Dot %q belongs to another endpoint; check dots list and select the original --base-url", s.ID)
	}
	if cmd.Flags().Changed("model") && s.Model != app.model {
		return conversation.Session{}, fmt.Errorf("Dot %q uses model %q", s.ID, s.Model)
	}
	if app.webSearch && s.API == conversation.Chat {
		return conversation.Session{}, errors.New("web search requires the Responses API")
	}
	if app.plan && s.API != conversation.Responses {
		return conversation.Session{}, errors.New("ChatGPT requires the Responses API")
	}
	return s, nil
}
