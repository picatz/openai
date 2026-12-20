//go:build !wasm

package main

import (
	"errors"
	"os"
	"path/filepath"

	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/internal/chatgpt"
	"github.com/spf13/cobra"
)

func withPlanFlag(cmd *cobra.Command) *cobra.Command {
	cmd.PersistentFlags().String("chatgpt", "", "Use a signed-in ChatGPT account by name (Responses only)")
	return cmd
}

func (app *application) usePlan(cmd *cobra.Command) error {
	if app.legacy || app.endpoint() != "https://api.openai.com/v1/" {
		return errors.New("--chatgpt requires the standard OpenAI endpoint and does not support --legacy")
	}
	// Only commands that start a new conversation need a model selection.
	// Dots remember their own model and listing history works offline.
	switch {
	case cmd.Parent().Name() == "responses" && (cmd.Name() == "get" || cmd.Name() == "delete" || cmd.Name() == "submit" || cmd.Name() == "cancel" || cmd.Name() == "wait" || cmd.Name() == "watch"):
		return errors.New("ChatGPT plans support Responses creation only")
	case cmd.Flags().Lookup("api") != nil:
		if api, _ := cmd.Flags().GetString("api"); api != "responses" {
			return errors.New("ChatGPT Dots require --api responses")
		}
		fallthrough
	case cmd.Name() == "responses" || cmd.Parent().Name() == "responses":
		if !cmd.Flags().Changed("model") && os.Getenv("OPENAI_MODEL") == "" {
			return errors.New("select a ChatGPT model with --model; see openai auth models [name]")
		}
	}
	name, _ := cmd.Flags().GetString("chatgpt")
	dir, err := chatgpt.Directory()
	if err != nil {
		return err
	}
	plan, err := chatgpt.Open(dir, name)
	if err != nil {
		return err
	}
	if app.historyDir != "" {
		app.historyDir = filepath.Join(app.historyDir, "chatgpt", plan.HistoryID())
	}
	// Construct just this service. The full SDK client inherits API keys,
	// organization, custom headers and endpoint overrides from the environment.
	opts := []option.RequestOption{option.WithBaseURL("https://api.openai.com/v1/"), option.WithHTTPClient(plan), option.WithMaxRetries(0)}
	if app.timeout > 0 {
		opts = append(opts, option.WithRequestTimeout(app.timeout))
	}
	app.client.Responses = responses.NewResponseService(opts...)
	app.plan = true
	return nil
}
