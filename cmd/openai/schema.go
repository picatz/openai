package main

import (
	"encoding/json"
	"encoding/json/jsontext"
	"errors"

	"github.com/picatz/openai/internal/safefile"
	"github.com/picatz/openai/structured"
	"github.com/spf13/cobra"
)

func (app *application) createStructured(cmd *cobra.Command, args []string) error {
	if app.plan || app.sessionID != "" || app.stream || app.webSearch {
		return errors.New("--schema requires a one-shot API request without streaming or web search")
	}
	path, _ := cmd.Flags().GetString("schema")
	f, err := safefile.OpenRegular(path)
	if err != nil {
		return err
	}
	schema, err := structured.ReadSchema(f)
	f.Close()
	if err != nil {
		return err
	}
	prompt, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
	if err != nil {
		return err
	}
	result, err := structured.Generate[jsontext.Value](cmd.Context(), &app.client.Responses, app.model, prompt, schema)
	if err != nil {
		return err
	}
	return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(result))
}
