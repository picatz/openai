package main

import (
	"context"
	"errors"
	"fmt"
	"github.com/picatz/openai/hosted"
	"regexp"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

var responseID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,256}$`)

func (app *application) addBackgroundCommands(parent *cobra.Command) {
	var persistent bool
	submit := &cobra.Command{Use: "submit [prompt]", Short: "Start a hosted background response and print its ID (temporary server storage)", Args: cobra.ArbitraryArgs}
	submit.Flags().BoolVar(&persistent, "persistent", false, "Request beta persistent reasoning with the hosted clock and a 24h deadline (requires --model, can incur substantial charges)")
	cancel := &cobra.Command{Use: "cancel <response-id>", Short: "Request cancellation of a hosted background response", Args: cobra.ExactArgs(1)}
	run := func(cmd *cobra.Command, args []string) error {
		if app.stream || app.sessionID != "" || app.webSearch || app.temporary || app.plan {
			return errors.New("hosted background commands require an API endpoint without streaming, chat history or web search")
		}
		opts := []option.RequestOption{option.WithMaxRetries(0), httpguard.LimitJSONResponse(32<<20, 64<<10)}
		var resp *responses.Response
		var err error
		if cmd == cancel {
			if !responseID.MatchString(args[0]) {
				return errors.New("invalid response ID")
			}
			resp, err = app.client.Responses.Cancel(cmd.Context(), args[0], opts...)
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
			resp, err = app.client.Responses.New(cmd.Context(), responses.ResponseNewParams{Background: openai.Bool(true), Store: openai.Bool(false), Model: app.model, Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)}}, opts...)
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
	parent.AddCommand(submit, cancel, wait)
}
