package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

func newBatchesCommand(app *application) *cobra.Command {
	root := &cobra.Command{Use: "batches", Short: "Submit and inspect API batches of JSONL requests"}
	var endpoint, after string
	var limit int64
	submit := &cobra.Command{Use: "submit <file-id>", Short: "Submit a batch input file and print the batch ID", Args: cobra.ExactArgs(1)}
	submit.Flags().StringVar(&endpoint, "endpoint", "/v1/responses", "Request path used by all JSONL entries")
	get := &cobra.Command{Use: "get <batch-id>", Short: "Show status and output and error file IDs", Args: cobra.ExactArgs(1)}
	cancel := &cobra.Command{Use: "cancel <batch-id>", Short: "Request cancellation of this batch", Args: cobra.ExactArgs(1)}
	list := &cobra.Command{Use: "list", Short: "List one page of batches", Args: cobra.NoArgs}
	list.Flags().Int64Var(&limit, "limit", 20, "Page size (1–100)")
	list.Flags().StringVar(&after, "after", "", "Continue after this batch ID")
	run := func(cmd *cobra.Command, args []string) error {
		if app.stream || app.sessionID != "" || app.temporary || app.webSearch || cmd.Flags().Changed("model") {
			return errors.New("batch request options belong in the JSONL input")
		}
		if len(args) > 0 && !remoteFileID.MatchString(args[0]) {
			return errors.New("invalid batch or file ID")
		}
		ctx := cmd.Context()
		svc := &app.client.Batches
		bound := httpguard.LimitJSONResponse(16<<20, 64<<10)
		var rows []openai.Batch
		var raw string
		if cmd == list {
			if limit < 1 || limit > 100 || after != "" && !remoteFileID.MatchString(after) {
				return errors.New("expected --limit 1 to 100 and a valid cursor")
			}
			q := openai.BatchListParams{Limit: openai.Int(limit)}
			if after != "" {
				q.After = openai.String(after)
			}
			p, err := svc.List(ctx, q, bound)
			if err != nil {
				return err
			}
			if p == nil || !p.JSON.Data.Valid() {
				return errors.New("missing batch list")
			}
			rows, raw = p.Data, p.RawJSON()
		} else {
			var b *openai.Batch
			var err error
			switch cmd {
			case submit:
				if !strings.HasPrefix(endpoint, "/v1/") || strings.ContainsAny(endpoint, "?# \r\n") || strings.Contains(endpoint, "..") {
					return errors.New("expected a /v1/ endpoint path")
				}
				b, err = svc.New(ctx, openai.BatchNewParams{InputFileID: args[0], Endpoint: openai.BatchNewParamsEndpoint(endpoint), CompletionWindow: openai.BatchNewParamsCompletionWindow24h}, bound, option.WithMaxRetries(0))
			case get:
				b, err = svc.Get(ctx, args[0], bound)
			case cancel:
				b, err = svc.Cancel(ctx, args[0], bound, option.WithMaxRetries(0))
			}
			if err != nil {
				return err
			}
			if b == nil || cmd != submit && b.ID != args[0] {
				return errors.New("unexpected batch ID")
			}
			rows, raw = []openai.Batch{*b}, b.RawJSON()
		}
		for _, b := range rows {
			if !remoteFileID.MatchString(b.ID) || b.Status == "" {
				return errors.New("invalid batch response")
			}
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			return json.NewEncoder(out).Encode(json.RawMessage(raw))
		}
		if cmd == submit {
			_, err := fmt.Fprintln(out, rows[0].ID)
			return err
		}
		for _, b := range rows {
			if _, err := fmt.Fprintf(out, "%s\t%s\t%s\t%s\n", b.ID, tableCell(string(b.Status)), tableCell(b.OutputFileID), tableCell(b.ErrorFileID)); err != nil {
				return err
			}
		}
		return nil
	}
	for _, cmd := range []*cobra.Command{submit, get, list, cancel} {
		cmd.RunE = run
		root.AddCommand(cmd)
	}
	return root
}
