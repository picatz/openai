//go:build !wasm

package main

import (
	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func newChatCommand(app *application) *cobra.Command {
	chatCommand := &cobra.Command{
		Use:   "chat [prompt]",
		Args:  cobra.ArbitraryArgs,
		Short: "Chat with the OpenAI API",
		RunE: func(cmd *cobra.Command, args []string) error {
			if _, _, tty := terminalFiles(cmd); !cmd.Flags().Changed("attach") && tty && len(args) == 0 && app.output == "text" {
				return app.runTUI(cmd, conversation.Chat)
			}
			if app.sessionID != "" {
				return app.runSessionPrompt(cmd, args, conversation.Chat)
			}
			return app.createChat(cmd, args)
		},
	}

	app.sessionAttachmentFlag(chatCommand)
	return chatCommand
}
