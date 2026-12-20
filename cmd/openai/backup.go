package main

import (
	"archive/tar"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/spf13/cobra"
)

func (app *application) backupCommand(open func() (dotStore, error)) *cobra.Command {
	var path string
	var files bool
	cmd := &cobra.Command{Use: "backup", Short: "Write portable transcripts for this endpoint to a new private tar file", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		if path == "" || path == "-" || app.sessionID != "" || app.temporary || app.stream || app.webSearch || cmd.Flags().Changed("model") {
			return errors.New("backup requires a new --file path and no inference flags")
		}
		store, err := open()
		if err != nil {
			return err
		}
		sessions, err := store.List()
		if err != nil {
			return err
		}
		count := 0
		err = writeNewFile(path, func(w io.Writer) error {
			archive := tar.NewWriter(w)
			for _, s := range sessions {
				if err := cmd.Context().Err(); err != nil {
					return err
				}
				if s.Endpoint != app.endpoint() {
					continue
				}
				data, err := json.Marshal(s.Transcript(files))
				if err != nil {
					return err
				}
				if len(data) > 8<<20 {
					return errors.New("transcript exceeds the 8 MiB import limit")
				}
				if err := archive.WriteHeader(&tar.Header{Name: s.ID + ".json", Mode: 0600, Size: int64(len(data)), ModTime: s.Updated}); err != nil {
					return err
				}
				if _, err := archive.Write(data); err != nil {
					return err
				}
				count++
			}
			if count == 0 {
				return errors.New("no records for this endpoint")
			}
			return archive.Close()
		})
		if err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]int{"records": count})
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), count)
		return err
	}}
	cmd.Flags().StringVar(&path, "file", "", "New private tar file (required)")
	cmd.Flags().BoolVar(&files, "include-files", false, "Include all local text snapshots")
	return cmd
}
