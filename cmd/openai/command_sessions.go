//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	tea "charm.land/bubbletea/v2"
	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/tui"
	"github.com/spf13/cobra"
)

func defaultHistoryDir() string {
	dir, err := os.UserConfigDir()
	if err != nil {
		return ""
	}
	return filepath.Join(dir, "openai", "sessions")
}
func (app *application) session(api conversation.API) (conversation.Session, *conversation.Store, error) {
	session := conversation.New(api, app.endpoint(), app.model)
	if app.temporary {
		if app.sessionID != "" {
			return session, nil, fmt.Errorf("--temporary and --session cannot be combined")
		}
		return session, nil, nil
	}
	if app.historyDir == "" {
		return session, nil, fmt.Errorf("cannot find a history directory; use --history-dir or --temporary")
	}
	store := &conversation.Store{Dir: app.historyDir}
	if app.sessionID != "" && app.sessionID != "new" {
		loaded, err := store.Load(app.sessionID)
		if err != nil {
			return session, nil, err
		}
		if loaded.API != api || loaded.Endpoint != app.endpoint() {
			return session, nil, fmt.Errorf("session belongs to another API or endpoint; use its original configuration or start a new session")
		}
		if loaded.Model != app.model {
			return session, nil, fmt.Errorf("session uses model %q; select it with --model or start a new session", loaded.Model)
		}
		session = loaded
	}
	return session, store, nil
}
func (app *application) runTUI(cmd *cobra.Command, api conversation.API) error {
	session, store, err := app.session(api)
	if err != nil {
		return err
	}
	return app.openTerminalSession(cmd, session, store, false)
}

func (app *application) openTerminalSession(cmd *cobra.Command, session conversation.Session, store *conversation.Store, pinned bool) error {
	in, out, ok := terminalFiles(cmd)
	if !ok {
		return fmt.Errorf("interactive chat requires terminal input and output; pass a prompt or pipe text instead")
	}
	ctx, cancel := context.WithCancel(cmd.Context())
	defer cancel()
	err := tui.Run(tui.Config{Pinned: pinned, Context: ctx, Backend: app.backend(), Session: session, Store: store, WebSearch: app.webSearch}, tea.WithInput(in), tea.WithOutput(out), tea.WithoutSignalHandler())
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return err
}
func newSessionsCommand(app *application) *cobra.Command {
	cmd := &cobra.Command{Use: "sessions", Short: "Inspect local conversation history"}
	app.addHistoryCommands(cmd, false, func() (dotStore, error) {
		if app.historyDir == "" {
			return nil, fmt.Errorf("missing history directory")
		}
		return &conversation.Store{Dir: app.historyDir}, nil
	})
	cmd.AddCommand(newSessionListCommand(app, false), newSessionListCommand(app, true), app.forkSession(), &cobra.Command{Use: "show <id>", Short: "Show a saved local conversation", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		s, err := (conversation.Store{Dir: app.historyDir}).Load(args[0])
		if err != nil {
			return err
		}
		if app.output == "json" {
			s.Files = nil // Only files read reveals local snapshots.
			return json.NewEncoder(cmd.OutOrStdout()).Encode(s)
		}
		for _, m := range s.Messages {
			if _, err := fmt.Fprintf(cmd.OutOrStdout(), "%s: %s\n\n", m.Role, m.Content); err != nil {
				return err
			}
		}
		return nil
	}})
	return cmd
}

// runSessionPrompt shares the same transport and durable history as the TUI.
// A failed/canceled request never modifies the saved conversation.
func (app *application) runSessionPrompt(cmd *cobra.Command, args []string, api conversation.API) error {
	session, store, err := app.session(api)
	if err != nil {
		return err
	}
	prompt, err := readSessionInput(cmd, args, session)
	if err != nil {
		return err
	}
	if store == nil {
		return app.sendSessionPrompt(cmd, session, nil, prompt)
	}
	return app.sendSessionPrompt(cmd, session, store.Save, prompt)
}

func newSessionListCommand(app *application, search bool) *cobra.Command {
	var limit int
	var idsOnly bool
	cmd := &cobra.Command{Use: "list", Short: "List local sessions, most recently updated first", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, args []string) error {
		if cmd.Flags().Changed("limit") && limit < 1 {
			return fmt.Errorf("--limit must be positive")
		}
		if app.historyDir == "" {
			return fmt.Errorf("missing history directory")
		}
		sessions, listErr := (conversation.Store{Dir: app.historyDir}).List()
		if _, partial := listErr.(conversation.PartialListError); listErr != nil && !partial {
			return listErr
		}
		if search {
			query := strings.ToLower(strings.TrimSpace(args[0]))
			if query == "" {
				return fmt.Errorf("empty search query")
			}
			sessions = slices.DeleteFunc(sessions, func(s conversation.Session) bool {
				for _, m := range s.Messages {
					if strings.Contains(strings.ToLower(m.Content), query) {
						return false
					}
				}
				return true
			})
		}
		if limit > 0 && limit < len(sessions) {
			sessions = sessions[:limit]
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			if idsOnly {
				ids := make([]string, len(sessions))
				for i, s := range sessions {
					ids[i] = s.ID
				}
				return errors.Join(json.NewEncoder(out).Encode(ids), listErr)
			}
			type summary struct {
				ID       string           `json:"id"`
				API      conversation.API `json:"api"`
				Model    string           `json:"model"`
				Title    string           `json:"title"`
				Endpoint string           `json:"endpoint"`
			}
			rows := make([]summary, 0, len(sessions))
			for _, s := range sessions {
				rows = append(rows, summary{s.ID, s.API, s.Model, s.Title(), s.Endpoint})
			}
			return errors.Join(json.NewEncoder(out).Encode(rows), listErr)
		}
		for _, s := range sessions {
			var err error
			if idsOnly {
				_, err = fmt.Fprintln(out, s.ID)
			} else {
				_, err = fmt.Fprintf(out, "%s\t%s\t%s\t%s\n", s.ID, s.API, tableCell(s.Model), tableCell(s.Title()))
			}
			if err != nil {
				return err
			}
		}
		return listErr
	}}
	if search {
		cmd.Use = "search <text>"
		cmd.Short = "Find local sessions containing literal text, ignoring case"
		cmd.Args = cobra.ExactArgs(1)
	}
	cmd.Flags().IntVar(&limit, "limit", 0, "Show at most this many sessions (default all)")
	cmd.Flags().BoolVar(&idsOnly, "ids-only", false, "Print only session IDs, one per line or as a JSON array")
	return cmd
}

func (app *application) forkSession() *cobra.Command {
	var files bool
	var last int
	cmd := &cobra.Command{Use: "fork <id>", Short: "Start a fresh session with the same visible messages", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if app.historyDir == "" || app.sessionID != "" || app.temporary || app.stream || app.webSearch || cmd.Flags().Changed("model") {
			return errors.New("fork requires a history directory and no inference flags")
		}
		store := conversation.Store{Dir: app.historyDir}
		source, err := store.Load(args[0])
		if err != nil {
			return err
		}
		if source.Endpoint != app.endpoint() {
			return errors.New("select the original endpoint before forking")
		}
		if cmd.Flags().Changed("last-turns") && last <= 0 {
			return errors.New("--last-turns must be positive")
		}
		fork, err := source.Fork(last, files)
		if err != nil {
			return err
		}
		if err := store.Save(&fork); err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]string{"id": fork.ID})
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), fork.ID)
		return err
	}}
	cmd.Flags().IntVar(&last, "last-turns", 0, "Keep instructions and the latest N complete exchanges (default all)")
	cmd.Flags().BoolVar(&files, "include-files", false, "Also copy local snapshots")
	return cmd
}
