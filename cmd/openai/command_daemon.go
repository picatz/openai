//go:build !wasm

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/dotrun"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

func (app *application) runQueue() (*dotrun.Queue, error) {
	scope := app.endpoint()
	if !app.plan {
		scope += "\x00" + os.Getenv("OPENAI_ORG_ID") + "\x00" + os.Getenv("OPENAI_PROJECT_ID")
	}
	return dotrun.Open(app.historyDir, scope)
}

func newDaemonCommand(app *application) *cobra.Command {
	daemon := &cobra.Command{Use: "daemon", Short: "Manage the local Dot worker for this endpoint and account"}
	var drain, notify bool
	serve := &cobra.Command{Use: "serve", Short: "Process queued runs in the foreground"}
	serve.Flags().BoolVar(&drain, "drain", false, "Exit when all queued runs finish")
	serve.Flags().BoolVar(&notify, "notify-ready", false, "Report startup to the parent process")
	serve.Flags().MarkHidden("notify-ready")
	for _, child := range []*cobra.Command{
		serve,
		{Use: "start", Short: "Start a persistent background worker"},
		{Use: "stop", Short: "Interrupt the current run and leave queued work pending"},
		{Use: "status", Short: "Check whether a local worker holds the queue"},
	} {
		child.Args = cobra.NoArgs
		child.RunE = func(cmd *cobra.Command, _ []string) error {
			for _, name := range []string{"session", "temporary", "legacy", "stream", "web-search", "model", "timeout"} {
				if cmd.Flags().Changed(name) {
					return fmt.Errorf("--%s is not supported by daemon", name)
				}
			}
			q, err := app.runQueue()
			if err != nil {
				return err
			}
			ctx := cmd.Context()
			switch cmd.Name() {
			case "status":
				if app.output == "json" {
					s, err := q.Snapshot(ctx)
					if err != nil {
						return err
					}
					return json.NewEncoder(cmd.OutOrStdout()).Encode(s)
				}
			case "serve":
				w, err := q.Start(ctx)
				if notify && errors.Is(err, dotrun.ErrRunning) {
					_, err = fmt.Fprintln(cmd.OutOrStdout(), "busy")
					return err
				}
				if err != nil {
					return err
				}
				defer w.Close()
				if notify {
					if _, err := fmt.Fprintln(cmd.OutOrStdout(), "ready"); err != nil {
						return err
					}
				}
				return w.Serve(ctx, drain, app.backgroundStep())
			case "start":
				if err := app.launchWorker(cmd, q, false); err != nil {
					return err
				}
			case "stop":
				if err := q.Stop(ctx); err != nil {
					return err
				}
				ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
				defer cancel()
				for {
					active, err := q.Active(ctx)
					if err != nil {
						return err
					}
					if !active {
						break
					}
					select {
					case <-ctx.Done():
						return ctx.Err()
					case <-time.After(50 * time.Millisecond):
					}
				}
			}
			active, err := q.Active(ctx)
			if err != nil {
				return err
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]bool{"running": active})
			}
			state := "stopped"
			if active {
				state = "running"
			}
			_, err = fmt.Fprintln(cmd.OutOrStdout(), state)
			return err
		}
		daemon.AddCommand(child)
	}
	return daemon
}

// Each job has a single deadline covering every step. Disable SDK retries:
// after a broken stream we cannot tell whether another request would duplicate work.
func workerOptions() []option.RequestOption {
	return []option.RequestOption{
		option.WithMaxRetries(0),
		option.WithHTTPClient(&http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}),
		httpguard.LimitResponse(32<<20, 64<<10),
	}
}

func (app *application) backgroundStep() dotrun.Step {
	store := conversation.NamedStore(filepath.Join(app.historyDir, "dots"))
	return func(ctx context.Context, job dotrun.Job, prompt string) dotrun.Outcome {
		s, err := store.Load(job.Dot)
		if err != nil {
			return dotrun.Outcome{Failure: "cannot read Dot history"}
		}
		if (!job.DotCreated.IsZero() && !s.Created.Equal(job.DotCreated)) || (job.DotCreated.IsZero() && !job.QueuedAt.IsZero() && s.Created.After(job.QueuedAt)) {
			return dotrun.Outcome{Failure: "Dot was replaced after submission"}
		}
		if job.Revision != 0 && s.Revision != job.Revision {
			return dotrun.Outcome{Failure: "Dot changed since review; preview the run again"}
		}
		if s.API != job.API || s.Endpoint != app.endpoint() || s.Model != job.Model || app.plan && s.API != conversation.Responses {
			return dotrun.Outcome{Failure: "Dot configuration changed; check the endpoint and model"}
		}
		result, err := generateTurn(ctx, app.backend(), &s, prompt, job.WebSearch, func(string) error { return nil })
		if err != nil {
			// Do not persist provider bodies, potentially sensitive URLs or headers.
			reason := "request failed or stream incomplete; check authentication and endpoint"
			var apiErr *openai.Error
			if errors.As(err, &apiErr) {
				reason = fmt.Sprintf("provider returned HTTP %d", apiErr.StatusCode)
			}
			return dotrun.Outcome{Failure: reason}
		}
		return dotrun.Outcome{Reply: result.Text, Commit: func() error { return store.Save(&s) }}
	}
}
