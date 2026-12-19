package main

import (
	"errors"

	"github.com/openai/openai-go/v3/option"
	"github.com/spf13/cobra"
)

// Only expose stateless commands. A WebAssembly host need not provide a
// terminal, secure local storage, process spawning or filesystem locks.
func (app *application) addCommands(root *cobra.Command) {
	root.AddCommand(newResponsesCommand(app), newDecisionsCommand(app), &cobra.Command{
		Use: "chat [prompt]", Short: "Create a Chat Completion", Args: cobra.ArbitraryArgs, RunE: app.createChat,
	})
	// Never turn a native command and its arguments into a prompt.
	for _, name := range []string{"audio", "auth", "assistant", "codex", "daemon", "doctor", "dots", "image", "live", "org", "sessions"} {
		root.AddCommand(&cobra.Command{Use: name, Hidden: true, RunE: func(cmd *cobra.Command, _ []string) error { return errors.New(cmd.Name() + " requires the native CLI") }})
	}
}

func (app *application) platformOptions(*cobra.Command) []option.RequestOption { return nil }

func (app *application) usePlan(*cobra.Command) error {
	return errors.New("ChatGPT sign-in requires the native CLI")
}

func (app *application) runResponses(cmd *cobra.Command, args []string) error {
	return app.createResponse(cmd, args)
}

func (app *application) runCreate(cmd *cobra.Command, args []string) error {
	return app.createResponse(cmd, args)
}
