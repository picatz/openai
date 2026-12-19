//go:build !wasm

package main

import (
	"fmt"

	"github.com/cockroachdb/pebble/v2"
	"github.com/cockroachdb/pebble/v2/vfs"
	"github.com/picatz/openai/internal/chat"
	"github.com/picatz/openai/internal/chat/storage"
	pebbleStorage "github.com/picatz/openai/internal/chat/storage/pebble"
	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

// Keep Pebble's recovery messages out of the chat UI while retaining errors.
type cacheLogger struct{ pebble.Logger }

func (cacheLogger) Infof(string, ...any) {}

func newChatCommand(app *application) *cobra.Command {
	chatCommand := &cobra.Command{
		Use:   "chat [prompt]",
		Args:  cobra.ArbitraryArgs,
		Short: "Chat with the OpenAI API",
		RunE: func(cmd *cobra.Command, args []string) error {
			if !app.legacy {
				if _, _, tty := terminalFiles(cmd); tty && len(args) == 0 && app.output == "text" {
					return app.runTUI(cmd, conversation.Chat)
				}
				if app.sessionID != "" {
					return app.runSessionPrompt(cmd, args, conversation.Chat)
				}
				return app.createChat(cmd, args)
			}
			if len(args) != 0 {
				return fmt.Errorf("legacy chat does not accept a prompt argument")
			}
			if app.sessionID != "" {
				return fmt.Errorf("--session is not supported by the legacy chat")
			}

			codec := &storage.JSONCodec[string, chat.ReqRespPair]{}

			var opts = &pebble.Options{
				Logger: cacheLogger{pebble.DefaultLogger},
				// Keep the on-disk format used by the v1 CLI.
				FormatMajorVersion: pebble.FormatVirtualSSTables,
			}

			if useTemp, _ := cmd.Flags().GetBool("temporary"); useTemp {
				opts.FS = vfs.NewMem()
			}

			storageBackend, err := pebbleStorage.NewBackend(chat.DefaultCachePath, opts, codec)
			if err != nil {
				return fmt.Errorf("failed to create pebble backend: %w", err)
			}
			defer storageBackend.Close(cmd.Context())

			chatSession, restore, err := chat.NewSession(cmd.Context(), &app.client, app.model, cmd.InOrStdin(), cmd.OutOrStdout(), storageBackend)
			if err != nil {
				return fmt.Errorf("failed to create chat session: %w", err)
			}
			defer restore()

			return chatSession.Run(cmd.Context())
		},
	}

	return chatCommand
}
