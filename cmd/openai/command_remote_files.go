package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"runtime"

	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

var remoteFileID = regexp.MustCompile(`^[A-Za-z0-9_-]{1,256}$`)

func newRemoteFilesCommand(app *application) *cobra.Command {
	group := &cobra.Command{Use: "files", Short: "Manage remote files on the selected API endpoint"}
	group.PersistentPreRunE = func(cmd *cobra.Command, args []string) error {
		for _, flag := range []string{"model", "web-search", "stream", "session", "temporary", "history-dir"} {
			if cmd.Flags().Changed(flag) {
				return fmt.Errorf("--%s is unsupported for remote files", flag)
			}
		}
		if len(args) > 0 && !remoteFileID.MatchString(args[0]) {
			return errors.New("invalid file ID")
		}
		return cmd.Root().PersistentPreRunE(cmd, args)
	}
	var after, purpose string
	var limit int64
	list := &cobra.Command{Use: "list", Short: "List one page of remote files", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		if limit < 1 || limit > 10000 || (after != "" && !remoteFileID.MatchString(after)) {
			return errors.New("expected --limit 1 to 10000 and a valid --after file ID")
		}
		q := openai.FileListParams{Limit: openai.Int(limit)}
		if after != "" {
			q.After = openai.String(after)
		}
		if purpose != "" {
			q.Purpose = openai.String(purpose)
		}
		page, err := app.client.Files.List(cmd.Context(), q, httpguard.LimitJSONResponse(16<<20, 64<<10))
		if err != nil {
			return err
		}
		if page == nil || !page.JSON.Data.Valid() {
			return errors.New("missing file list")
		}
		for _, f := range page.Data {
			if !remoteFileID.MatchString(f.ID) {
				return errors.New("invalid file ID in response")
			}
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(page.RawJSON()))
		}
		for _, f := range page.Data {
			if err := printFile(cmd.OutOrStdout(), f); err != nil {
				return err
			}
		}
		return nil
	}}
	list.Flags().Int64Var(&limit, "limit", 100, "Files per page (1 to 10000)")
	list.Flags().StringVar(&after, "after", "", "Start after this file ID")
	list.Flags().StringVar(&purpose, "purpose", "", "Filter by purpose")
	get := &cobra.Command{Use: "get <id>", Short: "Inspect remote file metadata", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		f, err := app.getRemoteFile(cmd, args[0])
		if err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(f.RawJSON()))
		}
		return printFile(cmd.OutOrStdout(), *f)
	}}
	var path string
	read := &cobra.Command{Use: "read <id>", Aliases: []string{"download"}, Short: "Stream exact file bytes to stdout", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if app.output != "text" || path == "" {
			return errors.New("read requires raw output and a nonempty destination")
		}
		download := func(w io.Writer) error {
			resp, err := app.client.Files.Content(cmd.Context(), args[0], httpguard.LimitResponse(512<<20, 64<<10))
			if err != nil {
				return err
			}
			defer resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return errors.New("expected a complete file response")
			}
			n, err := io.Copy(w, resp.Body)
			if err == nil && resp.ContentLength > 0 && resp.ContentLength != n {
				return io.ErrUnexpectedEOF
			}
			return err
		}
		if path != "-" {
			return writeNewFile(path, download)
		}
		return download(cmd.OutOrStdout())
	}}
	path = "-"
	if runtime.GOARCH != "wasm" {
		read.Flags().StringVar(&path, "file", "-", "New destination path, or - for stdout")
	}
	group.AddCommand(list, get, read, app.uploadCommand(), app.deleteRemoteFileCommand())
	return group
}

func (app *application) getRemoteFile(cmd *cobra.Command, id string) (*openai.FileObject, error) {
	f, err := app.client.Files.Get(cmd.Context(), id, httpguard.LimitJSONResponse(1<<20, 64<<10))
	if err != nil {
		return nil, err
	}
	if f == nil || f.ID != id {
		return nil, errors.New("file response ID does not match requested ID")
	}
	return f, nil
}

func printFile(w io.Writer, f openai.FileObject) error {
	_, err := fmt.Fprintf(w, "%s\t%d\t%s\t%s\n", f.ID, f.Bytes, tableCell(string(f.Purpose)), tableCell(f.Filename))
	return err
}
