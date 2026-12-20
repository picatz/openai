package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/hosted"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

var responseID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,256}$`)

func (app *application) addBackgroundCommands(parent *cobra.Command) {
	var persistent bool
	submit := &cobra.Command{Use: "submit [prompt]", Short: "Start a hosted background response and print its ID (temporary server storage)", Args: cobra.ArbitraryArgs}
	submit.Flags().BoolVar(&persistent, "persistent", false, "Request beta persistent reasoning with the hosted clock and a 24h deadline (requires --model, can incur substantial charges)")
	var events bool
	submit.Flags().BoolVar(&events, "events", false, "Stream hosted events as JSON Lines and enable later resumption")
	cancel := &cobra.Command{Use: "cancel <response-id>", Short: "Request cancellation of a hosted background response", Args: cobra.ExactArgs(1)}
	run := func(cmd *cobra.Command, args []string) error {
		if app.stream || app.sessionID != "" || app.webSearch || app.temporary || app.plan {
			return errors.New("hosted background commands require an API endpoint without streaming, chat history or web search")
		}
		if events && cmd.Flags().Changed("output") {
			return errors.New("--events emits JSON Lines and cannot be combined with --output")
		}
		opts := []option.RequestOption{option.WithMaxRetries(0)}
		var resp *responses.Response
		var err error
		if cmd == cancel {
			if !responseID.MatchString(args[0]) {
				return errors.New("invalid response ID")
			}
			resp, err = app.client.Responses.Cancel(cmd.Context(), args[0], append(opts, httpguard.LimitJSONResponse(32<<20, 64<<10))...)
		} else {
			if persistent {
				if !cmd.Flags().Changed("model") {
					return errors.New("--persistent requires an explicit supported --model")
				}
				// Beta fields are not yet typed in the pinned SDK.
				opts = append(opts, option.WithJSONSet("reasoning.experimental.persistent.deadline", "24h"), option.WithJSONSet("tools", []map[string]string{{"type": "clock"}}))
			}
			prompt, e := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
			if e != nil {
				return e
			}
			params := responses.ResponseNewParams{Background: openai.Bool(true), Store: openai.Bool(false), Model: app.model, Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)}}
			if events {
				// The JSON body limit is for non-streaming responses only.
				stream := app.client.Responses.NewStreaming(cmd.Context(), params, opts...)
				return writeEvents(cmd.Context(), stream, "jsonl", cmd.OutOrStdout())
			}
			resp, err = app.client.Responses.New(cmd.Context(), params, append(opts, httpguard.LimitJSONResponse(32<<20, 64<<10))...)
		}
		if err != nil {
			return err
		}
		if resp == nil || !responseID.MatchString(resp.ID) || cmd == cancel && resp.ID != args[0] || resp.Status == "" {
			return errors.New("invalid background response identity or status")
		}
		if app.output == "json" {
			return writeResponse(cmd.OutOrStdout(), app.output, resp)
		}
		if cmd == cancel {
			_, err = fmt.Fprintln(cmd.OutOrStdout(), tableCell(string(resp.Status)))
		} else {
			_, err = fmt.Fprintln(cmd.OutOrStdout(), resp.ID)
		}
		return err
	}
	submit.RunE, cancel.RunE = run, run
	var waitLimit time.Duration
	wait := &cobra.Command{Use: "wait <response-id>", Short: "Poll until completion without cancelling remote work on interrupt", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if app.stream || app.sessionID != "" || app.webSearch || app.temporary || app.plan || waitLimit <= 0 {
			return errors.New("wait requires a positive --wait-timeout and no session, search or stream flags")
		}
		ctx, cancel := context.WithTimeout(cmd.Context(), waitLimit)
		defer cancel()
		r, err := hosted.Wait(ctx, &app.client.Responses, args[0])
		if err != nil {
			return err
		}
		if app.output == "json" || r.Status == "completed" {
			if err := writeResponse(cmd.OutOrStdout(), app.output, r); err != nil {
				return err
			}
		}
		return responseError(r)
	}}
	wait.Flags().DurationVar(&waitLimit, "wait-timeout", 30*time.Minute, "Overall polling deadline, independent of per-request --timeout")
	var after int64
	watch := &cobra.Command{Use: "watch <response-id>", Short: "Read stored response events as JSON Lines", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		if !responseID.MatchString(args[0]) || app.stream || app.sessionID != "" || app.webSearch || app.temporary || app.plan || cmd.Flags().Changed("output") || after < 0 {
			return errors.New("watch expects a response ID and optional nonnegative --after sequence number")
		}
		var q responses.ResponseGetParams
		if cmd.Flags().Changed("after") {
			q.StartingAfter = openai.Int(after)
		}
		stream := app.client.Responses.GetStreaming(cmd.Context(), args[0], q, option.WithQuery("stream", "true"), option.WithMiddleware(bodylessStreamGET))
		return writeEvents(cmd.Context(), stream, "jsonl", cmd.OutOrStdout())
	}}
	watch.Flags().Int64Var(&after, "after", 0, "Resume after this stored event sequence number")
	parent.AddCommand(submit, cancel, wait, watch)
}

// The SDK adds {"stream":true} as a body even on GET. Keep the documented
// query parameter and avoid sending a GET body through intermediaries.
func bodylessStreamGET(r *http.Request, next option.MiddlewareNext) (*http.Response, error) {
	if r.Method == http.MethodGet && r.Body != nil {
		r.Body.Close()
		r.Body, r.GetBody, r.ContentLength = nil, nil, 0
		r.Header.Del("Content-Type")
		r.Header.Del("Content-Length")
	}
	return next(r)
}
