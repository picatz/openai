//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"

	"github.com/spf13/cobra"
)

type fileUsage struct {
	Files int64 `json:"files"`
	Bytes int64 `json:"bytes"`
}

func (u *fileUsage) add(bytes int64) { u.Files++; u.Bytes += bytes }

type historyUsage struct {
	Sessions fileUsage `json:"sessions"`
	Dots     fileUsage `json:"dots"`
	Runs     fileUsage `json:"run_metadata"`
	Inputs   fileUsage `json:"run_inputs"`
	Replies  fileUsage `json:"run_replies"`
	Total    fileUsage `json:"total"`
}

// Inspect known history locations without opening transcripts, following
// symlinks or creating directories. Include all ChatGPT account subtrees.
func measureHistory(ctx context.Context, root string) (historyUsage, error) {
	var usage historyUsage
	if root == "" {
		return usage, errors.New("specify a history directory")
	}
	root = filepath.Clean(root)
	info, err := os.Lstat(root)
	if errors.Is(err, os.ErrNotExist) {
		return usage, nil
	}
	if err != nil {
		return usage, err
	}
	if !info.IsDir() {
		return usage, errors.New("history must be a directory, not a symlink or file")
	}
	err = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if root == path || d.Type()&fs.ModeSymlink != 0 {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		parts := strings.Split(filepath.ToSlash(rel), "/")
		if parts[0] == "chatgpt" || parts[0] == "profiles" {
			if len(parts) <= 2 {
				return nil
			}
			parts = parts[2:]
		}
		if d.IsDir() {
			if len(parts) == 1 && parts[0] == "dots" {
				return nil
			}
			if parts[0] == "dot-runs" && (len(parts) <= 2 || len(parts) == 3 && (parts[2] == "pending" || parts[2] == "history")) {
				return nil
			}
			return fs.SkipDir
		}
		var bucket *fileUsage
		ext := filepath.Ext(d.Name())
		switch {
		case len(parts) == 1 && ext == ".json":
			bucket = &usage.Sessions
		case len(parts) == 2 && parts[0] == "dots" && ext == ".json":
			bucket = &usage.Dots
		case len(parts) == 4 && parts[0] == "dot-runs" && ext == ".json":
			bucket = &usage.Runs
		case len(parts) == 3 && parts[0] == "dot-runs" && ext == ".input":
			bucket = &usage.Inputs
		case len(parts) == 3 && parts[0] == "dot-runs" && ext == ".reply":
			bucket = &usage.Replies
		default:
			return nil
		}
		fi, err := d.Info()
		if err != nil {
			return err
		}
		if fi.Mode().IsRegular() {
			bucket.add(fi.Size())
			usage.Total.add(fi.Size())
		}
		return nil
	})
	return usage, err
}

func newStorageCommand(app *application) *cobra.Command {
	group := &cobra.Command{Use: "storage", Short: "Inspect local conversation and run data"}
	group.AddCommand(&cobra.Command{Use: "inspect", Short: "Count files and logical bytes across this history directory", Args: cobra.NoArgs,
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			for _, f := range []string{"base-url", "model", "session", "temporary", "legacy", "web-search", "stream", "timeout"} {
				if cmd.Flags().Changed(f) {
					return fmt.Errorf("--%s is unsupported for storage", f)
				}
			}
			if app.output != "text" && app.output != "json" {
				return errors.New("output must be text or json")
			}
			return app.selectProfile(cmd)
		},
		RunE: func(cmd *cobra.Command, _ []string) error {
			u, err := measureHistory(cmd.Context(), app.historyDir)
			if err != nil {
				return err
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(u)
			}
			w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
			fmt.Fprintln(w, "HISTORY\tFILES\tBYTES")
			for _, row := range []struct {
				name  string
				usage fileUsage
			}{{"Sessions", u.Sessions}, {"Dots", u.Dots}, {"Run metadata", u.Runs}, {"Run prompts", u.Inputs}, {"Run replies", u.Replies}, {"Total", u.Total}} {
				if _, err := fmt.Fprintf(w, "%s\t%d\t%d\n", row.name, row.usage.Files, row.usage.Bytes); err != nil {
					return err
				}
			}
			return w.Flush()
		}})
	return group
}
