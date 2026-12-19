package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) endpoint() string {
	if app.baseURL == "" {
		return "https://api.openai.com/v1/"
	}
	return strings.TrimRight(app.baseURL, "/") + "/"
}
func (app *application) backend() sdkBackend {
	return sdkBackend{plan: app.plan, client: &app.client, preserveReasoning: app.endpoint() == "https://api.openai.com/v1/"}
}

func (app *application) createChat(cmd *cobra.Command, args []string) error {
	prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
	if err != nil {
		return err
	}
	if app.webSearch {
		return errors.New("built-in web search is not supported by Chat Completions")
	}
	if app.stream {
		result, err := app.backend().Generate(cmd.Context(), conversation.Request{API: conversation.Chat, Model: app.model, Messages: []conversation.Message{{Role: "user", Content: prompt}}}, func(delta string) error {
			if app.output == "text" {
				_, err := io.WriteString(cmd.OutOrStdout(), delta)
				return err
			}
			return nil
		})
		if err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(struct {
				ID    string             `json:"id"`
				Text  string             `json:"text"`
				Usage conversation.Usage `json:"usage"`
			}{result.ResponseID, result.Text, result.Usage})
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout())
		return err
	}
	result, err := app.client.Chat.Completions.New(cmd.Context(), openai.ChatCompletionNewParams{Model: app.model, Messages: []openai.ChatCompletionMessageParamUnion{openai.UserMessage(prompt)}})
	if err != nil {
		return err
	}
	if len(result.Choices) != 1 {
		return fmt.Errorf("expected one completion choice, got %d", len(result.Choices))
	}
	choice := result.Choices[0]
	if choice.FinishReason != "stop" {
		return fmt.Errorf("chat completion did not finish normally: %s", choice.FinishReason)
	}
	if app.output == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(result.RawJSON()))
	}
	_, err = fmt.Fprintln(cmd.OutOrStdout(), choice.Message.Content+choice.Message.Refusal)
	return err
}
