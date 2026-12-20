package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"path/filepath"
	"runtime"
	"strings"
	"unicode"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/picatz/openai/internal/safefile"
	"github.com/spf13/cobra"
)

func (app *application) uploadCommand() *cobra.Command {
	var name, purpose, path string
	cmd := &cobra.Command{Use: "upload", Short: "Upload stdin or a regular file to the Files API", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		if cmd.Flags().Changed("file") && path == "" {
			return errors.New("empty --file path")
		}
		if path != "" && !cmd.Flags().Changed("name") {
			name = filepath.Base(path)
		}
		if strings.TrimSpace(name) == "" || name == "." || name == ".." || len(name) > 255 || strings.ContainsAny(name, "/\\\"") || strings.IndexFunc(name, unicode.IsControl) >= 0 {
			return errors.New("--name requires a filename without a path")
		}
		if !remoteFileID.MatchString(purpose) {
			return errors.New("invalid file purpose")
		}
		var input io.Reader
		var size int64
		if path != "" {
			file, err := safefile.OpenRegular(path)
			if err != nil {
				return err
			}
			defer file.Close()
			info, err := file.Stat()
			if err != nil {
				return err
			}
			size = info.Size()
			input = io.LimitReader(file, size)
		} else {
			data, err := readBoundedText(cmd.Context(), cmd.InOrStdin())
			if err != nil {
				return fmt.Errorf("upload stdin (up to 16 MiB): %w", err)
			}
			input, size = strings.NewReader(data), int64(len(data))
		}
		if size <= 0 || size > 512<<20 {
			return errors.New("expected a nonempty file up to 512 MiB")
		}
		f, err := app.uploadFile(cmd, input, size, name, purpose)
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
	if runtime.GOARCH != "wasm" {
		cmd.Flags().StringVar(&path, "file", "", "Stream a regular file up to 512 MiB instead of buffered stdin (16 MiB)")
	}
	cmd.Flags().StringVar(&name, "name", "", "Remote filename (required for stdin, otherwise defaults to basename)")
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

// Buffer only multipart framing. A fixed Content-Length prevents a truncated
// source from becoming a successful shorter upload. Never replay a live stream.
func (app *application) uploadFile(cmd *cobra.Command, input io.Reader, size int64, name, purpose string) (*openai.FileObject, error) {
	var frame bytes.Buffer
	w := multipart.NewWriter(&frame)
	if err := w.WriteField("purpose", purpose); err != nil {
		return nil, err
	}
	if _, err := w.CreateFormFile("file", name); err != nil {
		return nil, err
	}
	split := frame.Len()
	if err := w.Close(); err != nil {
		return nil, err
	}
	b := frame.Bytes()
	body := io.MultiReader(bytes.NewReader(b[:split]), input, bytes.NewReader(b[split:]))
	var result openai.FileObject
	err := app.client.Post(cmd.Context(), "files", nil, &result, option.WithRequestBody(w.FormDataContentType(), body), option.WithMiddleware(func(r *http.Request, next option.MiddlewareNext) (*http.Response, error) {
		r.ContentLength = size + int64(len(b))
		return next(r)
	}), option.WithMaxRetries(0), httpguard.LimitJSONResponse(1<<20, 64<<10))
	return &result, err
}
