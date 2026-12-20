package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"runtime"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/ssestream"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

const maxPromptBytes = 16 << 20

func newResponsesCommand(app *application) *cobra.Command {
	cmd := &cobra.Command{Use: "responses [-- prompt]", Args: explicitPrompt, Short: "Manage the OpenAI Responses API", RunE: app.runResponses}
	create := &cobra.Command{Use: "create [prompt]", Short: "Create a response (reads stdin when no prompt is given)"}
	if runtime.GOARCH != "wasm" {
		create.Flags().String("schema", "", "Request a strict JSON object using a local schema file")
	}
	create.Flags().Bool("events", false, "Stream Responses events as JSON Lines (one-shot only)")
	create.RunE = func(cmd *cobra.Command, args []string) error {
		events, _ := cmd.Flags().GetBool("events")
		if events {
			if app.sessionID != "" || cmd.Flags().Changed("output") || cmd.Flags().Changed("stream") && !app.stream {
				return fmt.Errorf("--events requires a one-shot request without --output or --stream=false")
			}
			app.stream = true
			app.output = "jsonl"
		}
		if cmd.Flags().Changed("schema") {
			return app.createStructured(cmd, args)
		}
		return app.runCreate(cmd, args)
	}
	app.sessionAttachmentFlag(create)
	app.addBackgroundCommands(cmd)
	cmd.AddCommand(
		&cobra.Command{Use: "chat", Short: "Start a Responses chat", Args: cobra.NoArgs, RunE: app.runResponses},
		create,
		&cobra.Command{Use: "get <response-id>", Short: "Retrieve a stored response by ID", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
			if !responseID.MatchString(args[0]) {
				return fmt.Errorf("invalid response ID")
			}
			resp, err := app.client.Responses.Get(cmd.Context(), args[0], responses.ResponseGetParams{}, httpguard.LimitJSONResponse(32<<20, 64<<10))
			if err != nil {
				return fmt.Errorf("get response: %w", err)
			}
			if resp == nil || resp.ID != args[0] {
				return fmt.Errorf("unexpected response ID")
			}
			return writeResponse(cmd.OutOrStdout(), app.output, resp)
		}},
		app.deleteResponseCommand(),
	)
	return cmd
}

func readPrompt(ctx context.Context, in io.Reader, args []string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if len(args) > 0 && !(len(args) == 1 && args[0] == "-") {
		prompt := strings.Join(args, " ")
		if strings.TrimSpace(prompt) == "" {
			return "", fmt.Errorf("prompt must not be empty")
		}
		if len(prompt) > maxPromptBytes {
			return "", fmt.Errorf("prompt exceeds 16 MiB")
		}
		return prompt, nil
	}
	text, err := readBoundedText(ctx, in)
	if err == nil && strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("prompt must not be empty; pass a prompt or pipe text on stdin")
	}
	return text, err
}

func readBoundedText(ctx context.Context, in io.Reader) (string, error) {
	// Reading a pipe may block; cancellation must still let the process exit.
	type result struct {
		data []byte
		err  error
	}
	done := make(chan result, 1)
	go func() { b, err := io.ReadAll(io.LimitReader(in, maxPromptBytes+1)); done <- result{b, err} }()
	select {
	case <-ctx.Done():
		return "", ctx.Err()
	case r := <-done:
		if r.err != nil {
			return "", fmt.Errorf("read prompt: %w", r.err)
		}
		if len(r.data) > maxPromptBytes {
			return "", fmt.Errorf("prompt exceeds 16 MiB")
		}
		return string(r.data), nil
	}
}

func (app *application) createResponse(cmd *cobra.Command, args []string) error {
	prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
	if err != nil {
		return err
	}
	params := responses.ResponseNewParams{
		Model: app.model, Store: openai.Bool(false),
		Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(prompt)},
	}
	if app.webSearch {
		params.Tools = []responses.ToolUnionParam{responses.ToolParamOfWebSearchPreview(responses.WebSearchPreviewToolTypeWebSearchPreview)}
	}
	if app.plan {
		params.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: []responses.ResponseInputItemUnionParam{responses.ResponseInputItemParamOfMessage(prompt, responses.EasyInputMessageRoleUser)}}
	}
	if app.stream || app.plan {
		return streamResponse(cmd.Context(), &app.client, params, app.output, cmd.OutOrStdout())
	}
	resp, err := app.client.Responses.New(cmd.Context(), params)
	if err != nil {
		return fmt.Errorf("create response: %w", err)
	}
	if err := responseError(resp); err != nil {
		return err
	}
	return writeResponse(cmd.OutOrStdout(), app.output, resp)
}

func responseError(resp *responses.Response) error {
	switch resp.Status {
	case "completed":
		return nil
	case "failed":
		return fmt.Errorf("response failed: %s", resp.Error.Message)
	case "incomplete":
		return fmt.Errorf("response incomplete: %s", resp.IncompleteDetails.Reason)
	default:
		return fmt.Errorf("response did not complete (status %q)", resp.Status)
	}
}

func writeResponse(out io.Writer, format string, resp *responses.Response) error {
	if format == "json" {
		// Preserve the API payload, including newly added fields unknown to this SDK.
		return json.NewEncoder(out).Encode(json.RawMessage(resp.RawJSON()))
	}
	_, err := fmt.Fprintln(out, responseText(resp))
	return err
}

func streamResponse(ctx context.Context, client *openai.Client, params responses.ResponseNewParams, format string, out io.Writer) error {
	stream := client.Responses.NewStreaming(ctx, params)
	return writeEvents(ctx, stream, format, out)
}
func writeEvents(ctx context.Context, stream *ssestream.Stream[responses.ResponseStreamEventUnion], format string, out io.Writer) error {
	defer stream.Close()
	for stream.Next() {
		event := stream.Current()
		if format == "jsonl" {
			if err := json.NewEncoder(out).Encode(json.RawMessage(event.RawJSON())); err != nil {
				return err
			}
		}
		switch event.Type {
		case "response.output_text.delta", "response.refusal.delta":
			if format == "text" {
				if _, err := io.WriteString(out, event.Delta); err != nil {
					return err
				}
			}
		case "response.completed":
			if err := responseError(&event.Response); err != nil {
				return err
			}
			if format == "jsonl" {
				return nil
			}
			if format == "json" {
				return writeResponse(out, format, &event.Response)
			}
			_, err := fmt.Fprintln(out)
			return err
		case "response.failed", "response.incomplete", "response.cancelled":
			return responseError(&event.Response)
		case "error":
			return fmt.Errorf("response stream: %s", event.Message)
		}
	}
	if err := stream.Err(); err != nil {
		return fmt.Errorf("response stream: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return fmt.Errorf("response stream ended before completion")
}

// responseText includes refusals, matching the streamed text behavior.
func responseText(resp *responses.Response) string {
	var text strings.Builder
	for _, item := range resp.Output {
		if item.Type != "message" {
			continue
		}
		for _, part := range item.Content {
			switch part.Type {
			case "output_text":
				text.WriteString(part.Text)
			case "refusal":
				text.WriteString(part.Refusal)
			}
		}
	}
	return text.String()
}

func (app *application) deleteResponseCommand() *cobra.Command {
	var apply bool
	cmd := &cobra.Command{Use: "delete <response-id>", Short: "Preview permanent deletion of a stored response", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		id := args[0]
		if !responseID.MatchString(id) {
			return fmt.Errorf("invalid response ID")
		}
		if app.sessionID != "" || app.temporary || app.stream || app.webSearch || cmd.Flags().Changed("model") {
			return fmt.Errorf("responses delete does not accept inference or session options")
		}
		if apply {
			if err := app.client.Responses.Delete(cmd.Context(), id, option.WithMaxRetries(0), httpguard.LimitResponse(1<<20, 64<<10)); err != nil {
				return fmt.Errorf("delete response: %w", err)
			}
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			return json.NewEncoder(out).Encode(map[string]any{"id": id, "deleted": apply, "endpoint": app.endpoint()})
		}
		if !apply {
			_, err := fmt.Fprintf(out, "Would permanently delete response %q at %s. Repeat with --apply to delete.\n", id, tableCell(app.endpoint()))
			return err
		}
		_, err := fmt.Fprintf(out, "Deleted response %q\n", id)
		return err
	}}
	cmd.Flags().BoolVar(&apply, "apply", false, "Permanently delete the stored response")
	return cmd
}
