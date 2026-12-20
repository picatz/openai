package main

import (
	"errors"

	"github.com/openai/openai-go/v3/option"
	"github.com/spf13/cobra"
)

// Browser hosts can opt into local conversations by providing IndexedDB.
func (app *application) addCommands(root *cobra.Command) {
	root.AddCommand(newResponsesCommand(app), newDecisionsCommand(app), &cobra.Command{
		Use: "chat [prompt]", Short: "Create a Chat Completion", Args: cobra.ArbitraryArgs, RunE: app.createChat,
	})
	// Never turn a native command and its arguments into a prompt.
	nativeOnly := []string{"audio", "auth", "assistant", "codex", "computer", "daemon", "doctor", "image", "live", "org", "sessions", "storage", "workspace"}
	if browserDots != nil {
		root.AddCommand(newDotsCommand(app, browserDots, nil))
	} else {
		nativeOnly = append(nativeOnly, "dots")
	}
	for _, name := range nativeOnly {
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

var browserDots func() (dotStore, error)

// WASM hosts only persist named Dots.
func (*application) sessionAttachmentFlag(*cobra.Command) {}
