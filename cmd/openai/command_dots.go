package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"
	"time"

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

type dotStore interface {
	Load(string) (conversation.Session, error)
	Save(*conversation.Session) error
	Delete(conversation.Session) error
	List() ([]conversation.Session, error)
}

func newDotsCommand(app *application, open func() (dotStore, error), interactive func(*cobra.Command, conversation.Session) error, extra ...*cobra.Command) *cobra.Command {
	dots := &cobra.Command{Use: "dots", Short: "Keep named conversations with their own instructions and history"}
	var api, instructions, from string
	var stdinInstructions bool
	var store dotStore
	prepare := func(cmd *cobra.Command, _ []string) error {
		for _, name := range []string{"session", "legacy", "temporary"} {
			if cmd.Flags().Changed(name) {
				return fmt.Errorf("--%s is not supported by dots", name)
			}
		}
		var err error
		store, err = open()
		return err
	}
	create := &cobra.Command{
		Use: "create <name>", Short: "Create a Dot locally without contacting the endpoint", Args: cobra.ExactArgs(1), PreRunE: prepare,
		RunE: func(cmd *cobra.Command, args []string) error {
			protocol := conversation.API(api)
			model := app.model
			if cmd.Flags().Changed("from") {
				source, err := store.Load(from)
				if err != nil {
					return err
				}
				if source.Endpoint != app.endpoint() {
					return errors.New("source Dot belongs to another endpoint")
				}
				if !cmd.Flags().Changed("api") {
					protocol = source.API
				}
				if !cmd.Flags().Changed("model") {
					model = source.Model
				}
				if !cmd.Flags().Changed("instructions") && len(source.Messages) > 0 && source.Messages[0].Role == "system" {
					instructions = source.Messages[0].Content
				}
			}
			if app.plan && protocol != conversation.Responses {
				return errors.New("ChatGPT Dots require --api responses")
			}
			if protocol != conversation.Responses && protocol != conversation.Chat {
				return fmt.Errorf("--api must be responses or chat")
			}
			if strings.TrimSpace(model) == "" {
				return errors.New("model must not be blank")
			}
			if stdinInstructions {
				text, err := readInstructions(cmd, 1<<20)
				if err != nil {
					return err
				}
				instructions = text
			}
			s := conversation.New(protocol, app.endpoint(), model)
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
	create.Flags().StringVar(&from, "from", "", "Copy settings and instructions from a Dot without its conversation")
	create.Flags().StringVar(&api, "api", "responses", "API protocol (responses or chat)")
	create.Flags().StringVar(&instructions, "instructions", "", "System instructions saved with this Dot")
	create.Flags().BoolVar(&stdinInstructions, "instructions-stdin", false, "Read system instructions from stdin (up to 1 MiB)")
	list := &cobra.Command{
		Use: "list", Short: "List Dots without showing conversation content", Args: cobra.NoArgs, PreRunE: prepare,
		RunE: func(cmd *cobra.Command, _ []string) error {
			sessions, listErr := store.List()
			if _, partial := listErr.(conversation.PartialListError); listErr != nil && !partial {
				return listErr
			}
			rows := make([]dotSummary, 0, len(sessions))
			for _, s := range sessions {
				rows = append(rows, describeDot(s))
			}
			if app.output == "json" {
				return errors.Join(json.NewEncoder(cmd.OutOrStdout()).Encode(rows), listErr)
			}
			w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "NAME\tAPI\tMODEL\tENDPOINT")
			for _, r := range rows {
				if _, err := fmt.Fprintf(w, "%s\t%s\t%s\t%s\n", r.Name, r.API, tableCell(r.Model), tableCell(r.Endpoint)); err != nil {
					return err
				}
			}
			return errors.Join(w.Flush(), listErr)
		},
	}
	chat := &cobra.Command{
		Use: "chat <name> [prompt]", Short: "Resume a Dot interactively, with a prompt, or from stdin", Args: cobra.MinimumNArgs(1), PreRunE: prepare,
		RunE: func(cmd *cobra.Command, args []string) error {
			s, err := app.loadDot(cmd, store, args[0])
			if err != nil {
				return err
			}
			if !cmd.Flags().Changed("attach") && interactive != nil && len(args) == 1 && app.output == "text" {
				return interactive(cmd, s)
			}
			prompt, err := readSessionInput(cmd, args[1:], s)
			if err != nil {
				return err
			}
			return app.sendSessionPrompt(cmd, s, store.Save, prompt)
		},
	}
	attachmentFlag(chat)
	var reveal bool
	inspect := &cobra.Command{Use: "inspect <name>", Short: "Inspect settings and usage without revealing conversation text", Args: cobra.ExactArgs(1), PreRunE: prepare,
		RunE: func(cmd *cobra.Command, args []string) error {
			s, err := store.Load(args[0])
			if err != nil {
				return err
			}
			info := struct {
				dotSummary
				Turns        int                `json:"turns"`
				Usage        conversation.Usage `json:"usage"`
				Updated      time.Time          `json:"updated"`
				Instructions *string            `json:"instructions,omitempty"`
			}{dotSummary: describeDot(s), Usage: s.Usage, Updated: s.Updated}
			for _, m := range s.Messages {
				if m.Role == "assistant" {
					info.Turns++
				}
			}
			if reveal && len(s.Messages) > 0 && s.Messages[0].Role == "system" {
				info.Instructions = &s.Messages[0].Content
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(info)
			}
			w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintf(w, "Name\t%s\nAPI\t%s\nModel\t%s\nEndpoint\t%s\nTurns\t%d\nTokens\t%d\nUpdated\t%s\n", info.Name, info.API, tableCell(info.Model), tableCell(info.Endpoint), info.Turns, info.Usage.Total, info.Updated.Format(time.RFC3339))
			if info.Instructions != nil {
				fmt.Fprintf(w, "Instructions\t%q\n", *info.Instructions)
			}
			return w.Flush()
		}}
	inspect.Flags().BoolVar(&reveal, "instructions", false, "Include the saved system instructions")
	dots.AddCommand(create, list, chat, inspect)
	app.addHistoryCommands(dots, true, open)
	for _, c := range extra {
		c.PreRunE = prepare
		dots.AddCommand(c)
	}
	return dots
}

func (app *application) loadDot(cmd *cobra.Command, store dotStore, name string) (conversation.Session, error) {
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
