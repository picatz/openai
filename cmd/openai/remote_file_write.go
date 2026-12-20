package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"unicode"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

func (app *application) uploadCommand() *cobra.Command {
	var name, purpose string
	cmd := &cobra.Command{Use: "upload", Short: "Upload up to 16 MiB of stdin to the Files API", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		if strings.TrimSpace(name) == "" || name == "." || name == ".." || len(name) > 255 || strings.ContainsAny(name, "/\\\"") || strings.IndexFunc(name, unicode.IsControl) >= 0 {
			return errors.New("--name requires a filename without a path")
		}
		if !remoteFileID.MatchString(purpose) {
			return errors.New("invalid file purpose")
		}
		// The SDK buffers multipart bodies. Bound stdin before starting any request.
		data, err := readBoundedText(cmd.Context(), cmd.InOrStdin())
		if err != nil {
			return fmt.Errorf("upload stdin (up to 16 MiB): %w", err)
		}
		if len(data) == 0 {
			return errors.New("empty file input")
		}
		f, err := app.client.Files.New(cmd.Context(), openai.FileNewParams{File: openai.File(strings.NewReader(data), name, "application/octet-stream"), Purpose: openai.FilePurpose(purpose)}, option.WithMaxRetries(0), httpguard.LimitJSONResponse(1<<20, 64<<10))
		if err != nil {
			return err
		}
		if f == nil || !remoteFileID.MatchString(f.ID) {
			return errors.New("missing uploaded file ID")
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(f.RawJSON()))
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), f.ID)
		return err
	}}
	cmd.Flags().StringVar(&name, "name", "", "Remote filename (required)")
	cmd.Flags().StringVar(&purpose, "purpose", "user_data", "Intended file purpose")
	return cmd
}

func (app *application) deleteRemoteFileCommand() *cobra.Command {
	var apply bool
	cmd := &cobra.Command{Use: "delete <id>", Short: "Preview permanent remote file deletion", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		id := args[0]
		f, err := app.getRemoteFile(cmd, id)
		if err != nil {
			return err
		}
		if apply {
			deleted, err := app.client.Files.Delete(cmd.Context(), id, option.WithMaxRetries(0), httpguard.LimitJSONResponse(1<<20, 64<<10))
			if err != nil {
				return err
			}
			if deleted == nil || !deleted.Deleted || deleted.ID != id {
				return errors.New("server did not confirm deletion of the requested file")
			}
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(struct {
				ID       string `json:"id"`
				Filename string `json:"filename"`
				Endpoint string `json:"endpoint"`
				Deleted  bool   `json:"deleted"`
			}{id, f.Filename, app.endpoint(), apply})
		}
		if apply {
			_, err = fmt.Fprintln(cmd.OutOrStdout(), id)
		} else {
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "Would permanently delete %s (%q) at %s and remove it from vector stores. Repeat with --apply to delete.\n", id, f.Filename, tableCell(app.endpoint()))
		}
		return err
	}}
	cmd.Flags().BoolVar(&apply, "apply", false, "Permanently delete this API file")
	return cmd
}
