//go:build !wasm

package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"net/http"
	"os"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/computer"
	"github.com/picatz/openai/decisions"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/picatz/openai/workflow"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

type workflowReview struct {
	capture   func() (image.Image, error)
	Decisions *decisions.Batch `json:"decisions,omitempty"`
	Function  string           `json:"function,omitempty"`
	Steps     []workflow.Step  `json:"steps"`
	Input     workflow.Kind    `json:"input"`
	Output    workflow.Kind    `json:"output"`
	Endpoint  string           `json:"endpoint,omitempty"`
	Model     string           `json:"model,omitempty"`
	Frame     string           `json:"frame_sha256,omitempty"`
	Approval  string           `json:"approval,omitempty"`
}

func newWorkflowCommand(app *application) *cobra.Command {
	root := &cobra.Command{Use: "workflow", Short: "Check and run bounded pipelines with explicit tool access"}
	check := &cobra.Command{Use: "check <plan.json>", Short: "Validate offline and show the configuration for review", Args: cobra.ExactArgs(1)}
	run := &cobra.Command{Use: "run <plan.json>", Short: "Process stdin and write the final result", Args: cobra.ExactArgs(1)}
	var approval, frame, function, questions string
	root.PersistentFlags().StringVar(&questions, "questions", "", "Reviewed model and question batch for decisions steps")
	root.PersistentFlags().StringVar(&function, "function", "", "Bind one Responses function name and process a function_call item")
	root.PersistentFlags().StringVar(&frame, "frame", "", "Operator-selected, redacted PNG for computer.observe")
	var trace bool
	run.Flags().StringVar(&approval, "approve", "", "Reviewed configuration fingerprint from workflow check")
	run.Flags().BoolVar(&trace, "trace", false, "Write step IDs and tool names to stderr")
	execute := func(cmd *cobra.Command, args []string) error {
		for _, f := range []string{"session", "temporary", "history-dir", "legacy", "stream", "web-search"} {
			if cmd.Flags().Changed(f) {
				return fmt.Errorf("--%s is unsupported for workflows", f)
			}
		}
		file, err := os.Open(args[0])
		if err != nil {
			return err
		}
		defer file.Close()
		plan, err := workflow.Decode(file)
		if err != nil {
			return err
		}
		var review workflowReview
		var authorized bool
		observation := computer.NewObservation(func(context.Context, string) bool { return authorized && review.capture != nil }, func(context.Context) (image.Image, error) { return review.capture() })
		tools := map[string]workflow.Tool{"computer.observe": observation.Tool(), "json.get": workflow.Field(), "json.string": workflow.Unquote(), "respond": app.responseTool()}
		batch, err := app.configureDecisions(plan, tools, questions)
		if err != nil {
			return err
		}
		prog, err := workflow.Compile(plan, tools)
		if err != nil {
			return err
		}
		handle := workflow.Handler(prog.Run)
		if cmd.Flags().Changed("function") {
			handle, err = prog.Function(function)
			if err != nil {
				return err
			}
		}
		review, err = app.reviewWorkflow(plan, tools, function, frame, batch)
		if err != nil {
			return err
		}
		out := cmd.OutOrStdout()
		if cmd == check {
			enc := json.NewEncoder(out)
			if app.output == "text" {
				enc.SetIndent("", "  ")
			}
			return enc.Encode(review)
		}
		if review.Approval != approval {
			return errors.New("approval mismatch; review workflow check and pass its --approve fingerprint for protected tools")
		}
		authorized = review.Approval != "" && approval == review.Approval
		if f, ok := out.(*os.File); ok && review.Output == computer.Screenshot && term.IsTerminal(int(f.Fd())) {
			return errors.New("redirect sensitive screenshot output to a trusted destination")
		}
		if app.timeout <= 0 {
			return errors.New("workflow run requires a positive --timeout")
		}
		ctx, cancel := context.WithTimeout(cmd.Context(), app.timeout)
		defer cancel()
		in := cmd.InOrStdin()
		if f, ok := in.(*os.File); ok && term.IsTerminal(int(f.Fd())) {
			return errors.New("pipe workflow input on stdin")
		}
		input, err := readPrompt(ctx, in, nil)
		if err != nil {
			return err
		}
		result, err := handle(ctx, input, func(_ context.Context, c workflow.Call) bool {
			if trace {
				if _, err := fmt.Fprintf(cmd.ErrOrStderr(), "%s\t%s\n", c.ID, c.Tool); err != nil {
					return false
				}
			}
			switch c.Tool {
			case "json.get", "json.string":
				return true
			case "respond", "computer.observe", "decisions":
				return authorized
			default:
				return false
			}
		})
		if err != nil {
			return err
		}
		if function != "" {
			return json.NewEncoder(out).Encode(json.RawMessage(result))
		}
		if app.output == "json" {
			if review.Output == workflow.JSON || review.Output == computer.Screenshot {
				return json.NewEncoder(out).Encode(json.RawMessage(result))
			}
			return json.NewEncoder(out).Encode(result)
		}
		if f, ok := out.(*os.File); ok && term.IsTerminal(int(f.Fd())) {
			result = strings.Map(func(r rune) rune {
				if r == '\n' || r == '\t' {
					return r
				}
				if r < 32 || r >= 127 && r < 160 {
					return '�'
				}
				return r
			}, result)
		}
		_, err = io.WriteString(out, result)
		return err
	}
	check.RunE = execute
	run.RunE = execute
	root.AddCommand(check, run)
	return root
}

func (app *application) responseTool() workflow.Tool {
	return workflow.Tool{Input: workflow.Text, Output: workflow.Text, Validate: func(s string) error {
		if strings.TrimSpace(s) == "" {
			return errors.New("set with to the model instructions")
		}
		return nil
	}, Run: func(ctx context.Context, c workflow.Call) (string, error) {
		opts := append(app.workflowOptions(), httpguard.LimitJSONResponse(workflow.MaxValueBytes, 64<<10))
		resp, err := app.client.Responses.New(ctx, responses.ResponseNewParams{Model: app.model, Store: openai.Bool(false), Instructions: openai.String(c.With), Input: responses.ResponseNewParamsInputUnion{OfString: openai.String(c.Input)}},
			opts...)
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		if err != nil || resp == nil || resp.Status != "completed" || resp.OutputText() == "" {
			return "", errors.New("Responses request did not return completed text")
		}
		return resp.OutputText(), nil
	}}
}

func (app *application) reviewWorkflow(plan workflow.Plan, tools map[string]workflow.Tool, function, frame string, batch *decisions.Batch) (workflowReview, error) {
	review := workflowReview{Decisions: batch, Function: function, Steps: plan.Steps, Input: tools[plan.Steps[0].Tool].Input, Output: tools[plan.Steps[len(plan.Steps)-1].Tool].Output}
	for _, s := range plan.Steps {
		if s.Tool == "respond" {
			review.Endpoint = app.endpoint()
			review.Model = app.model
		}
	}
	if batch != nil {
		review.Endpoint = app.endpoint()
	}
	if review.Output == computer.Screenshot {
		var err error
		review.Frame, review.capture, err = readFrame(frame)
		if err != nil {
			return workflowReview{}, err
		}
	} else if frame != "" {
		return workflowReview{}, errors.New("--frame requires computer.observe")
	}
	if review.Endpoint != "" || review.Frame != "" {
		b, err := json.Marshal(review)
		if err != nil {
			return workflowReview{}, err
		}
		review.Approval = fmt.Sprintf("%x", sha256.Sum256(b))
	}

	return review, nil
}

func (app *application) workflowOptions() []option.RequestOption {
	client := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	return []option.RequestOption{option.WithBaseURL(app.endpoint()), option.WithHTTPClient(client), option.WithMaxRetries(0)}
}
