//go:build !wasm

package main

import (
	"errors"
	"os"
	"path/filepath"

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
	root.PersistentFlags().BoolVar(&app.legacy, "legacy", false, "Retired terminal mode")
	_ = root.PersistentFlags().MarkHidden("legacy")
	root.PersistentFlags().BoolVarP(&app.temporary, "temporary", "t", false, "Do not save local session history")
	root.PersistentFlags().StringVar(&app.historyDir, "history-dir", defaultHistoryDir(), "Local session history directory")
	root.PersistentFlags().StringVar(&app.sessionID, "session", "", "Continue a local session ID, or use new to create one")
	root.AddCommand(newComputerCommand())
	root.AddCommand(newWebhooksCommand())
	root.AddCommand(newStorageCommand(app))
	root.AddCommand(newWorkspaceCommand(app, nil), newOrgCommand(app, nil), newDoctorCommand(app), newAuthCommand(), withPlanFlag(newDaemonCommand(app)))
	root.AddCommand(withPlanFlag(app.nativeDots()))
	root.AddCommand(withPlanFlag(newResponsesCommand(app)), newChatCommand(app), newImageCommand(app), newAssistantCommand(), withPlanFlag(newSessionsCommand(app)), newDecisionsCommand(app), newAudioCommand(app), newLiveCommand(app), newCodexCommand())
	app.addProfiles(root)
}

func terminalFiles(cmd *cobra.Command) (*os.File, *os.File, bool) {
	in, inOK := cmd.InOrStdin().(*os.File)
	out, outOK := cmd.OutOrStdout().(*os.File)
	return in, out, inOK && outOK && term.IsTerminal(int(in.Fd())) && term.IsTerminal(int(out.Fd()))
}

func (app *application) runResponses(cmd *cobra.Command, args []string) error {
	if _, _, interactive := terminalFiles(cmd); interactive && len(args) == 0 && app.output == "text" {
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

func (app *application) nativeDots() *cobra.Command {
	var store *conversation.Store
	open := func() (dotStore, error) {
		if app.historyDir == "" {
			return nil, errors.New("cannot find a history directory; use --history-dir")
		}
		store = conversation.NamedStore(filepath.Join(app.historyDir, "dots"))
		return store, nil
	}
	interactive := func(cmd *cobra.Command, s conversation.Session) error {
		if _, _, tty := terminalFiles(cmd); tty {
			return app.openTerminalSession(cmd, s, store, true)
		}
		prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), nil)
		if err != nil {
			return err
		}
		return app.sendSessionPrompt(cmd, s, store.Save, prompt)
	}
	return newDotsCommand(app, open, interactive, app.runCommands()...)
}

func (app *application) sessionAttachmentFlag(cmd *cobra.Command) {
	attachmentFlag(cmd)
	cmd.PreRunE = func(cmd *cobra.Command, _ []string) error {
		if cmd.Flags().Changed("attach") && (app.sessionID == "" || app.sessionID == "new") {
			return errors.New("--attach requires an existing --session ID")
		}
		return nil
	}
}
