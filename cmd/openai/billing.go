//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/spf13/cobra"
)

func addBillingCommands(org *cobra.Command, app *application, service *openai.AdminOrganizationService) {
	var from, until, page, project, group string
	usage := &cobra.Command{Use: "usage", Short: "Daily completion usage grouped by project and model", Args: cobra.NoArgs}
	costs := &cobra.Command{Use: "costs", Short: "Inspect daily API organization costs in UTC", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		start, err := time.Parse(time.DateOnly, from)
		if err != nil || start.Unix() < 0 {
			return errors.New("provide --from YYYY-MM-DD (UTC)")
		}
		params := openai.AdminOrganizationUsageCostsParams{StartTime: start.Unix(), Limit: openai.Int(31)}
		if cmd.Flags().Changed("until") {
			end, err := time.Parse(time.DateOnly, until)
			if err != nil || !end.After(start) {
				return errors.New("--until must be a date after --from")
			}
			params.EndTime = openai.Int(end.Unix())
		}
		if page != "" {
			params.Page = openai.String(page)
		}
		if cmd.Flags().Changed("project") {
			if project == "" {
				return errors.New("missing project ID")
			}
			params.ProjectIDs = []string{project}
		}
		if cmd == usage {
			report, err := service.Usage.Completions(cmd.Context(), openai.AdminOrganizationUsageCompletionsParams{StartTime: params.StartTime, EndTime: params.EndTime, ProjectIDs: params.ProjectIDs, Page: params.Page, Limit: params.Limit, BucketWidth: "1d", GroupBy: []string{"project_id", "model"}})
			if err != nil {
				return orgError(err)
			}
			if report == nil || !report.JSON.Data.Valid() || !report.JSON.HasMore.Valid() || report.HasMore && (report.NextPage == "" || report.NextPage == page) {
				return errors.New("invalid usage page")
			}
			out := cmd.OutOrStdout()
			if app.output == "json" {
				return json.NewEncoder(out).Encode(json.RawMessage(report.RawJSON()))
			}
			for _, b := range report.Data {
				if !b.JSON.StartTime.Valid() || !b.JSON.Results.Valid() {
					return errors.New("invalid usage bucket")
				}
				for _, r := range b.Results {
					if !r.JSON.InputTokens.Valid() || !r.JSON.OutputTokens.Valid() || !r.JSON.NumModelRequests.Valid() {
						return errors.New("missing usage metrics")
					}
					if _, err := fmt.Fprintf(out, "%s\t%s\t%s\t%d\t%d\t%d\n", time.Unix(b.StartTime, 0).UTC().Format(time.DateOnly), tableCell(r.ProjectID), tableCell(r.Model), r.NumModelRequests, r.InputTokens, r.OutputTokens); err != nil {
						return err
					}
				}
			}
			if report.HasMore {
				_, err = fmt.Fprintf(cmd.ErrOrStderr(), "More usage available. Repeat with --page %q\n", report.NextPage)
			}
			return err
		}
		switch group {
		case "":
		case "project_id", "line_item":
			params.GroupBy = []string{group}
		default:
			return errors.New("--group-by must be project_id or line_item")
		}
		report, err := service.Usage.Costs(cmd.Context(), params)
		if err != nil {
			return orgError(err)
		}
		if report == nil || !report.JSON.Data.Valid() || !report.JSON.HasMore.Valid() || report.HasMore && (report.NextPage == "" || report.NextPage == page) {
			return errors.New("invalid organization costs page")
		}
		out := cmd.OutOrStdout()
		if app.output == "json" {
			return json.NewEncoder(out).Encode(json.RawMessage(report.RawJSON()))
		}
		for _, bucket := range report.Data {
			if !bucket.JSON.StartTime.Valid() || !bucket.JSON.Results.Valid() {
				return errors.New("invalid cost bucket")
			}
			day := time.Unix(bucket.StartTime, 0).UTC().Format(time.DateOnly)
			for _, r := range bucket.Results {
				// The SDK's float64 field may round small charges. Read the original number.
				var amount struct {
					Value json.Number `json:"value"`
				}
				if r.Object != "organization.costs.result" || r.Amount.Currency == "" || json.Unmarshal([]byte(r.Amount.RawJSON()), &amount) != nil || amount.Value == "" {
					return errors.New("invalid cost amount")
				}
				if _, err := fmt.Fprintf(out, "%s\t%s\t%s\t%s\t%s\n", day, amount.Value, tableCell(r.Amount.Currency), tableCell(r.ProjectID), tableCell(r.LineItem)); err != nil {
					return err
				}
			}
		}
		if report.HasMore {
			_, err = fmt.Fprintf(cmd.ErrOrStderr(), "More costs available. Repeat with --page %q\n", report.NextPage)
		}
		return err
	}}
	usage.RunE = costs.RunE
	for _, c := range []*cobra.Command{usage, costs} {
		c.Flags().StringVar(&from, "from", "", "First UTC day, YYYY-MM-DD (required)")
		c.Flags().StringVar(&until, "until", "", "Exclusive end date, YYYY-MM-DD")
		c.Flags().StringVar(&project, "project", "", "Filter by project ID")
		c.Flags().StringVar(&page, "page", "", "Continuation from next_page")

	}
	costs.Flags().StringVar(&group, "group-by", "", "Group by project_id or line_item")
	limit := &cobra.Command{Use: "spend-limit", Short: "Inspect the organization hard spend limit", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		l, err := service.SpendLimit.Get(cmd.Context())
		if err != nil {
			return orgError(err)
		}
		if l == nil || !l.JSON.ThresholdAmount.Valid() || l.ThresholdAmount < 0 || l.Currency != "USD" || l.Interval != "month" || l.Enforcement.Status == "" {
			return errors.New("invalid organization spend limit")
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(l.RawJSON()))
		}
		_, err = fmt.Fprintf(cmd.OutOrStdout(), "USD %d.%02d/month\t%s\n", l.ThresholdAmount/100, l.ThresholdAmount%100, tableCell(l.Enforcement.Status))
		return err
	}}
	org.AddCommand(costs, limit, usage)
}
