//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"
	"unicode"

	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/dotrun"
	"github.com/spf13/cobra"
)

func (app *application) runCommands() []*cobra.Command {
	var follow []string
	var queueOnly, dryRun bool
	var revision int
	var created string
	submit := &cobra.Command{Use: "run <name> [prompt]", Short: "Queue a background conversation and print its run ID", Args: cobra.MinimumNArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if app.stream {
			return errors.New("background runs cannot stream to the terminal")
		}
		s, err := app.loadDot(cmd, conversation.NamedStore(filepath.Join(app.historyDir, "dots")), args[0])
		if err != nil {
			return err
		}
		if cmd.Flags().Changed("if-created") && created != s.Created.UTC().Format(time.RFC3339Nano) {
			return errors.New("Dot creation time does not match; preview the run again")
		}
		if cmd.Flags().Changed("if-revision") && (revision < 1 || revision != s.Revision) {
			return errors.New("Dot revision does not match; preview the run again")
		}
		if _, _, tty := terminalFiles(cmd); tty && len(args) == 1 {
			return errors.New("provide a prompt or pipe it on stdin")
		}
		prompt, err := readSessionInput(cmd, args[1:], s)
		if err != nil {
			return err
		}
		job := dotrun.Job{DotCreated: s.Created, Dot: s.ID, Model: s.Model, API: s.API, Timeout: app.timeout, WebSearch: app.webSearch, Revision: revision}
		prompts := append([]string{prompt}, follow...)
		if dryRun {
			if err := job.Validate(prompts); err != nil {
				return err
			}
			return app.previewRun(cmd, job, s.Revision, len(s.Messages), len(prompts), queueOnly)
		}
		q, err := app.runQueue()
		if err != nil {
			return err
		}
		r, err := q.Enqueue(cmd.Context(), job, prompts)
		if err != nil {
			return err
		}
		var launchErr error
		if !queueOnly {
			if err := app.launchWorker(cmd, q, true); err != nil {
				launchErr = fmt.Errorf("submitted %s but could not confirm worker startup: %w; check daemon status before starting daemon serve", r.ID, err)
			}
		}
		if app.output == "json" {
			err = json.NewEncoder(cmd.OutOrStdout()).Encode(r)
		} else {
			_, err = fmt.Fprintln(cmd.OutOrStdout(), r.ID)
		}
		return errors.Join(err, launchErr)
	}}
	attachmentFlag(submit)
	submit.Flags().BoolVar(&dryRun, "dry-run", false, "Preview destination, history and tools without sending or queuing work")
	submit.Flags().StringVar(&created, "if-created", "", "Require the Dot creation timestamp from --dry-run")
	submit.Flags().IntVar(&revision, "if-revision", 0, "Require the reviewed starting revision before dispatch")
	submit.Flags().StringArrayVar(&follow, "then", nil, "Follow-up prompt after a successful turn (repeat up to 7 times)")
	submit.Flags().BoolVar(&queueOnly, "queue-only", false, "Skip worker startup (an active daemon still processes this run)")
	var limit int
	list := &cobra.Command{Use: "runs [name]", Short: "List recent runs, newest first", Args: cobra.MaximumNArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if limit < 1 {
			return errors.New("--limit must be positive")
		}
		q, err := app.runQueue()
		if err != nil {
			return err
		}
		rows, err := q.List(cmd.Context(), strings.Join(args, ""), limit)
		if err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(rows)
		}
		w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
		fmt.Fprintln(w, "ID\tDOT\tSTATUS\tSTEPS\tCREATED")
		for _, r := range rows {
			fmt.Fprintf(w, "%s\t%s\t%s\t%d/%d\t%s\n", r.ID, r.Dot, r.Status, r.Completed, r.Steps, r.Created.Format(time.RFC3339))
		}
		return w.Flush()
	}}
	list.Flags().IntVar(&limit, "limit", 20, "Maximum number of runs")
	cancel := &cobra.Command{Use: "cancel <id>", Short: "Cancel a queued or running job, preserving completed turns", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		q, err := app.runQueue()
		if err != nil {
			return err
		}
		if err = q.Cancel(cmd.Context(), args[0]); err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]string{"id": args[0], "status": "cancelled"})
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), "cancelled", args[0])
		return err
	}}
	show := &cobra.Command{Use: "show [id]", Short: "Show all saved replies for a run (default latest)", Args: cobra.MaximumNArgs(1), RunE: app.inspectRun}
	wait := &cobra.Command{Use: "wait [id]", Short: "Wait for a run and print its final reply (default latest)", Args: cobra.MaximumNArgs(1), RunE: app.inspectRun}
	return []*cobra.Command{submit, list, show, wait, cancel, app.pruneRuns()}
}

func (app *application) inspectRun(cmd *cobra.Command, args []string) error {
	q, err := app.runQueue()
	if err != nil {
		return err
	}
	ctx := cmd.Context()
	var r dotrun.Run
	if len(args) == 1 {
		r, err = q.Get(ctx, args[0])
	} else {
		var runs []dotrun.Run
		runs, err = q.List(ctx, "", 1)
		if err == nil && len(runs) == 0 {
			return errors.New("no runs yet")
		}
		if err == nil {
			r = runs[0]
		}
	}
	if err != nil {
		return err
	}
	wait := cmd.Name() == "wait"
	if wait && r.Finished == nil {
		if cmd.Flags().Changed("timeout") && app.timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, app.timeout)
			defer cancel()
		}
		r, err = waitRun(ctx, q, r)
		if err != nil {
			return err
		}
	}
	out := cmd.OutOrStdout()
	replies := make([]string, r.Completed)
	for i := range replies {
		replies[i], err = q.Reply(r, i+1)
		if err != nil {
			return err
		}
	}
	if app.output == "json" {
		err = json.NewEncoder(out).Encode(struct {
			dotrun.Run
			Replies []string `json:"replies"`
		}{r, replies})
	} else if !wait {
		_, err = fmt.Fprintf(out, "%s  %s  %s  %d/%d  %s\n", r.ID, r.Dot, r.Status, r.Completed, r.Steps, r.Created.Format(time.RFC3339))
		if err == nil && r.Error != "" {
			_, err = fmt.Fprintln(out, r.Error)
		}
		for i, reply := range replies {
			if err != nil {
				return err
			}
			_, err = fmt.Fprintf(out, "\nStep %d\n%s\n", i+1, plainReply(reply))
		}
	} else if r.Status == dotrun.Succeeded && len(replies) > 0 {
		_, err = fmt.Fprintln(out, plainReply(replies[len(replies)-1]))
	}
	if err == nil && wait && r.Status != dotrun.Succeeded {
		return fmt.Errorf("run %s %s", r.ID, strings.TrimSpace(string(r.Status)+" "+r.Error))
	}
	return err
}

func plainReply(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '\n' || r == '\t' || unicode.IsPrint(r) {
			return r
		}
		return -1
	}, s)
}

func waitRun(ctx context.Context, q *dotrun.Queue, r dotrun.Run) (dotrun.Run, error) {
	tick := time.NewTicker(200 * time.Millisecond)
	defer tick.Stop()
	for r.Finished == nil {
		active, err := q.Active(ctx)
		if err != nil {
			return r, err
		}
		r, err = q.Get(ctx, r.ID)
		if err != nil {
			return r, err
		}
		if r.Finished != nil {
			break
		}
		if !active && r.Status == dotrun.Queued {
			return r, errors.New("run queued with no active worker; use openai daemon start")
		}
		select {
		case <-ctx.Done():
			return r, ctx.Err()
		case <-tick.C:
		}
	}
	return r, nil
}

func (app *application) previewRun(cmd *cobra.Command, job dotrun.Job, revision, messages, steps int, queueOnly bool) error {
	tools := []string{}
	if job.WebSearch {
		tools = append(tools, "web_search")
	}
	names, _ := cmd.Flags().GetStringArray("attach")
	preview := struct {
		Attachments []string `json:"attachments,omitempty"`
		dotrun.Job
		Endpoint      string   `json:"endpoint"`
		RevisionNow   int      `json:"revision"`
		SavedMessages int      `json:"saved_messages"`
		Steps         int      `json:"steps"`
		QueueOnly     bool     `json:"queue_only"`
		ProviderTools []string `json:"provider_tools"`
		LocalTools    []string `json:"local_tools"`
	}{names, job, app.endpoint(), revision, messages, steps, queueOnly, tools, []string{}}
	if app.output == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(preview)
	}
	if len(names) > 0 {
		if _, err := fmt.Fprintln(cmd.OutOrStdout(), "Attached files:", strings.Join(names, ", ")); err != nil {
			return err
		}
	}
	search := "none"
	if job.WebSearch {
		search = "web search"
	}
	mode := "start worker if needed"
	if queueOnly {
		mode = "enqueue only (an active worker can dispatch)"
	}
	_, err := fmt.Fprintf(cmd.OutOrStdout(), "Preview only — %s (revision %d)\nReview    --if-revision %d --if-created %s\nEndpoint  %s\nAPI       %s / %s\nInput     Dot history (%d saved messages) and %d prompt(s)\nTools     provider: %s, local: none\nTimeout   %s for the run\nDispatch  %s\n", job.Dot, revision, revision, job.DotCreated.UTC().Format(time.RFC3339Nano), tableCell(preview.Endpoint), job.API, tableCell(job.Model), messages, steps, search, job.Timeout, mode)
	return err
}
