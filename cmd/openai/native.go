//go:build !wasm

package main

import (
	"os"

	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

func (app *application) platformOptions(cmd *cobra.Command) []option.RequestOption {
	app.historyRoot = app.historyDir
	if cmd.Name() == "serve" && cmd.Parent().Name() == "daemon" {
		app.timeout = 0
		return workerOptions()
	}

	return nil
}

func (app *application) addCommands(root *cobra.Command) {
	root.PersistentFlags().BoolVar(&app.legacy, "legacy", false, "Use the previous terminal interface and history")
	root.PersistentFlags().BoolVarP(&app.temporary, "temporary", "t", false, "Do not save local session history")
	root.PersistentFlags().StringVar(&app.historyDir, "history-dir", defaultHistoryDir(), "Local session history directory")
	root.PersistentFlags().StringVar(&app.sessionID, "session", "", "Continue a local session ID, or use new to create one")
	root.AddCommand(newOrgCommand(app, nil), newDoctorCommand(app), newAuthCommand(), withPlanFlag(newDaemonCommand(app)))
	root.AddCommand(withPlanFlag(newDotsCommand(app)))
	root.AddCommand(withPlanFlag(newResponsesCommand(app)), newChatCommand(app), newImageCommand(app), newAssistantCommand(), withPlanFlag(newSessionsCommand(app)), newDecisionsCommand(app), newAudioCommand(app), newLiveCommand(app), newCodexCommand())
}

func terminalFiles(cmd *cobra.Command) (*os.File, *os.File, bool) {
	in, inOK := cmd.InOrStdin().(*os.File)
	out, outOK := cmd.OutOrStdout().(*os.File)
	return in, out, inOK && outOK && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

func (app *application) runResponses(cmd *cobra.Command, args []string) error {
	if in, out, interactive := terminalFiles(cmd); interactive && len(args) == 0 && app.output == "text" {
		if app.legacy {
			return startResponsesChat(cmd.Context(), &app.client, app.model, in, out)
		}
		return app.runTUI(cmd, conversation.Responses)
	}
	return app.runCreate(cmd, args)
}

func (app *application) runCreate(cmd *cobra.Command, args []string) error {
	if app.sessionID != "" {
		return app.runSessionPrompt(cmd, args, conversation.Responses)
	}
	return app.createResponse(cmd, args)
}
