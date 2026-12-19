package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/picatz/openai/internal/conversation"
	"github.com/spf13/cobra"
)

func (app *application) sendSessionPrompt(cmd *cobra.Command, session conversation.Session, save func(*conversation.Session) error, prompt string) error {
	result, err := generateTurn(cmd.Context(), app.backend(), &session, prompt, app.webSearch, func(delta string) error {
		if app.stream && app.output == "text" {
			_, err := io.WriteString(cmd.OutOrStdout(), delta)
			return err
		}
		return nil
	})
	if err != nil {
		return err
	}
	var saveErr error
	if save != nil {
		if err := save(&session); err != nil {
			saveErr = fmt.Errorf("reply received but local history was not saved: %w", err)
		}
	}

	if app.output == "json" {
		err := json.NewEncoder(cmd.OutOrStdout()).Encode(struct {
			SessionID  string             `json:"session_id"`
			ResponseID string             `json:"response_id"`
			Text       string             `json:"text"`
			Usage      conversation.Usage `json:"usage"`
			Saved      bool               `json:"saved"`
		}{session.ID, result.ResponseID, result.Text, result.Usage, save != nil && saveErr == nil})
		return errors.Join(saveErr, err)
	}

	if app.stream {
		_, err = fmt.Fprintln(cmd.OutOrStdout())
	} else {
		_, err = fmt.Fprintln(cmd.OutOrStdout(), result.Text)
	}
	if err != nil {
		return err
	}
	if save != nil && saveErr == nil {
		_, err = fmt.Fprintln(cmd.ErrOrStderr(), "Session:", session.ID)
	}
	return errors.Join(saveErr, err)
}

// generateTurn stages a complete reply in memory. The caller owns the commit.
func generateTurn(ctx context.Context, backend conversation.Backend, session *conversation.Session, prompt string, webSearch bool, emit func(string) error) (conversation.Result, error) {
	messages := append(append([]conversation.Message(nil), session.Messages...), conversation.Message{Role: "user", Content: prompt})
	result, err := backend.Generate(ctx, conversation.Request{API: session.API, Model: session.Model, Messages: messages, ResponsesItems: session.ResponsesItems, WebSearch: webSearch}, emit)
	if err != nil {
		return result, err
	}
	session.Messages = append(messages, conversation.Message{Role: "assistant", Content: result.Text})
	session.ResponsesItems = result.ResponsesItems
	session.LastResponseID = result.ResponseID
	session.Usage.Input += result.Usage.Input
	session.Usage.Output += result.Usage.Output
	session.Usage.Total += result.Usage.Total
	return result, nil
}
