package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"text/tabwriter"
	"unicode"

	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/httpguard"
	"github.com/spf13/cobra"
)

// Keep values from remote services inside a single terminal table cell.
func tableCell(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsPrint(r) {
			return r
		}
		return '�'
	}, s)
}

func newModelsCommand(app *application) *cobra.Command {
	cmd := &cobra.Command{Use: "models", Short: "Discover models on the selected API endpoint"}
	run := func(cmd *cobra.Command, args []string) error {
		if app.stream || app.webSearch || app.sessionID != "" {
			return errors.New("models does not support streaming, search or sessions")
		}
		var rows []openai.Model
		var raw string
		limit := httpguard.LimitJSONResponse(16<<20, 64<<10)
		if len(args) == 0 {
			page, err := app.client.Models.List(cmd.Context(), limit)
			if err != nil {
				return err
			}
			if page == nil || !page.JSON.Data.Valid() {
				return errors.New("missing model list in API response")
			}
			rows, raw = page.Data, page.RawJSON()
		} else {
			if args[0] == "." || args[0] == ".." || strings.TrimSpace(args[0]) == "" {
				return errors.New("invalid model ID")
			}
			m, err := app.client.Models.Get(cmd.Context(), args[0], limit)
			if err != nil {
				return err
			}
			if m == nil || m.ID == "" {
				return errors.New("missing model in API response")
			}
			rows, raw = []openai.Model{*m}, m.RawJSON()
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(raw))
		}
		w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
		fmt.Fprintln(w, "ID\tOWNER\tSHUTDOWN")
		for _, m := range rows {
			date := "-"
			if !m.ShutdownDate.IsZero() {
				date = m.ShutdownDate.Format("2006-01-02")
			}
			if _, err := fmt.Fprintf(w, "%s\t%s\t%s\n", tableCell(m.ID), tableCell(m.OwnedBy), date); err != nil {
				return err
			}
		}
		return w.Flush()
	}
	cmd.AddCommand(&cobra.Command{Use: "list", Short: "List visible API models", Args: cobra.NoArgs, RunE: run}, &cobra.Command{Use: "get <id>", Short: "Look up a model by ID", Args: cobra.ExactArgs(1), RunE: run})
	return cmd
}
