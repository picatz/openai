package main

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/picatz/openai/decisions"
	"github.com/spf13/cobra"
)

func newDecisionsCommand(app *application) *cobra.Command {
	cmd := &cobra.Command{Use: "decisions", Short: "Evaluate typed predicate, choice, or score questions (beta)"}
	for _, kind := range []string{"predicate", "choice", "score"} {
		var question, name, model string
		var choices, levels []string
		child := &cobra.Command{Use: kind + " [input]", Short: "Evaluate a " + kind + " question", RunE: func(cmd *cobra.Command, args []string) error {
			if app.stream {
				return fmt.Errorf("Decisions streaming is not supported by this command")
			}
			input, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
			if err != nil {
				return err
			}
			q := decisions.Question{Type: kind, Name: name, Instructions: question}
			for _, value := range choices {
				label, description, ok := strings.Cut(value, "=")
				if !ok {
					return fmt.Errorf("choice must be value=description")
				}
				q.Choices = append(q.Choices, decisions.Choice{Value: strings.TrimSpace(label), Description: strings.TrimSpace(description)})
			}
			for _, value := range levels {
				label, description, ok := strings.Cut(value, "=")
				if !ok {
					return fmt.Errorf("level must be label=description")
				}
				q.Levels = append(q.Levels, decisions.Level{Label: strings.TrimSpace(label), Description: strings.TrimSpace(description)})
			}
			return app.evaluate(cmd, decisions.Request{Model: model, Input: input, Questions: []decisions.Question{q}})
		}}
		child.Flags().StringVar(&model, "model", "gpt-6-luna", "Decisions model")
		child.Flags().StringVar(&question, "question", "", "Question instructions")
		child.Flags().StringVar(&name, "name", "result", "Answer name")
		if kind == "choice" {
			child.Flags().StringArrayVar(&choices, "choice", nil, "Choice value=description (repeat in order)")
		}
		if kind == "score" {
			child.Flags().StringArrayVar(&levels, "level", nil, "Score level label=description (repeat from lowest to highest)")
		}
		child.MarkFlagRequired("question")
		cmd.AddCommand(child)
	}
	var path string
	batch := &cobra.Command{Use: "batch [input]", Short: "Ask several questions about one input in a single request", RunE: func(cmd *cobra.Command, args []string) error {
		if app.stream {
			return fmt.Errorf("Decisions streaming is not supported by this command")
		}
		if path == "-" && (len(args) == 0 || len(args) == 1 && args[0] == "-") {
			return fmt.Errorf("when --questions reads stdin, supply the input as an argument")
		}
		b, err := readQuestions(cmd, path)
		if err != nil {
			return err
		}
		if cmd.Flags().Changed("model") {
			b.Model = app.model
		}
		input, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
		if err != nil {
			return err
		}
		return app.evaluate(cmd, b.Request(input))
	}}
	batch.Flags().StringVar(&path, "questions", "", "JSON question file, or - for stdin with an input argument")
	batch.MarkFlagRequired("questions")
	validate := &cobra.Command{Use: "validate [file]", Short: "Check a batch question set offline (default stdin)", Args: cobra.MaximumNArgs(1), PersistentPreRunE: offlineFlags, RunE: func(cmd *cobra.Command, args []string) error {
		path := "-"
		if len(args) > 0 {
			path = args[0]
		}
		b, err := readQuestions(cmd, path)
		if err != nil {
			return err
		}
		if app.output == "json" {
			return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]any{"valid": true, "questions": len(b.Questions)})
		}
		_, err = fmt.Fprintf(cmd.OutOrStdout(), "Valid question set (%d)\n", len(b.Questions))
		return err
	}}
	cmd.AddCommand(batch, validate)
	return cmd
}

func readQuestions(cmd *cobra.Command, path string) (decisions.Batch, error) {
	if path == "-" {
		// A pipe may stay open after cancellation. Let the CLI exit promptly.
		type result struct {
			batch decisions.Batch
			err   error
		}
		input := cmd.InOrStdin()
		done := make(chan result, 1)
		go func() { b, err := decisions.DecodeBatch(input); done <- result{b, err} }()
		select {
		case <-cmd.Context().Done():
			return decisions.Batch{}, cmd.Context().Err()
		case r := <-done:
			return r.batch, r.err
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return decisions.Batch{}, err
	}
	defer f.Close()
	return decisions.DecodeBatch(f)
}

func (app *application) evaluate(cmd *cobra.Command, req decisions.Request) error {
	result, err := decisions.Create(cmd.Context(), &app.client, req)
	if err != nil {
		return err
	}
	if app.output == "json" {
		return json.NewEncoder(cmd.OutOrStdout()).Encode(result.Raw)
	}
	for _, a := range result.Answers {
		switch a.Type {
		case "refusal":
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "%s\trefusal", tableCell(a.Name))
		case "predicate":
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "%s\tprobability=%.6f\n", tableCell(a.Name), *a.Probability)
		case "choice":
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "%s\t%s", tableCell(a.Name), tableCell(a.Choice))
		case "score":
			_, err = fmt.Fprintf(cmd.OutOrStdout(), "%s\tscore=%.6f", tableCell(a.Name), *a.Score)
		}
		if err != nil {
			return err
		}
		if a.Type != "predicate" {
			if a.Confidence != nil {
				_, err = fmt.Fprintf(cmd.OutOrStdout(), "\tconfidence=%.6f", *a.Confidence)
				if err != nil {
					return err
				}
			}
			_, err = fmt.Fprintln(cmd.OutOrStdout())
		}

		if err != nil {
			return err
		}
	}
	return nil
}
