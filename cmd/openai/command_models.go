package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"text/tabwriter"
	"time"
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
	var through string
	check := &cobra.Command{Use: "check [id]", Short: "Check advertised shutdown dates for a model (defaults to the selected text model)", Args: cobra.MaximumNArgs(1)}
	check.Flags().StringVar(&through, "through", "", "Last required date, YYYY-MM-DD (default today UTC)")
	run := func(cmd *cobra.Command, args []string) error {
		if app.stream || app.webSearch || app.sessionID != "" {
			return errors.New("models does not support streaming, search or sessions")
		}
		if cmd == check {
			if len(args) == 0 {
				args = []string{app.model}
			} else if cmd.Flags().Changed("model") {
				return errors.New("choose either a model ID or --model")
			}
			if !cmd.Flags().Changed("through") {
				through = time.Now().UTC().Format(time.DateOnly)
			}
			if _, err := time.Parse(time.DateOnly, through); err != nil {
				return errors.New("--through requires YYYY-MM-DD")
			}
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
			if cmd == check {
				if m.ID != args[0] {
					return errors.New("model response ID does not match requested ID")
				}
				return reportShutdown(cmd, app.output, through, m)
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
	check.RunE = run
	cmd.AddCommand(check, &cobra.Command{Use: "list", Short: "List visible API models", Args: cobra.NoArgs, RunE: run}, &cobra.Command{Use: "get <id>", Short: "Look up a model by ID", Args: cobra.ExactArgs(1), RunE: run})
	return cmd
}

// An explicit null means no shutdown was announced. A missing field is common
// on compatible endpoints and gives us no lifecycle information.
func reportShutdown(cmd *cobra.Command, format, through string, m *openai.Model) error {
	raw := m.JSON.ShutdownDate.Raw()
	var shutdown *string
	var date string
	status := "unknown"
	var failure error
	switch raw {
	case "":
		failure = errors.New("provider omitted shutdown_date")
	case "null":
		status = "unannounced"
	default:
		if json.Unmarshal([]byte(raw), &date) != nil {
			return errors.New("invalid shutdown_date")
		}
		if _, err := time.Parse(time.DateOnly, date); err != nil {
			return errors.New("invalid shutdown_date")
		}
		shutdown = &date
		if date <= through {
			status = "shutdown_by_deadline"
			failure = errors.New("announced shutdown falls on or before the required date")
		} else {
			status = "shutdown_after_deadline"
		}
	}
	out := cmd.OutOrStdout()
	if format == "json" {
		if err := json.NewEncoder(out).Encode(map[string]any{"id": m.ID, "through": through, "status": status, "shutdown_date": shutdown}); err != nil {
			return err
		}
	} else {
		if date == "" {
			date = "-"
		}
		if _, err := fmt.Fprintf(out, "%s\t%s\t%s\n", tableCell(m.ID), status, date); err != nil {
			return err
		}
	}
	return failure
}
