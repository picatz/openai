//go:build !wasm

package main

import (
	"errors"

	"github.com/picatz/openai/decisions"
	"github.com/picatz/openai/workflow"
)

func (app *application) configureDecisions(plan workflow.Plan, tools map[string]workflow.Tool, path string) (*decisions.Batch, error) {
	required := false
	for _, s := range plan.Steps {
		if s.Tool == "decisions" {
			required = true
			break
		}
	}
	if !required {
		if path != "" {
			return nil, errors.New("--questions requires a decisions step")
		}
		return nil, nil
	}
	if path == "" {
		return nil, errors.New("provide a Decisions model and question batch with --questions")
	}
	batch, err := readQuestionFile(path)
	if err != nil {
		return nil, err
	}
	tool, err := batch.Tool(&app.client, app.workflowOptions()...)
	if err != nil {
		return nil, err
	}
	tools["decisions"] = tool
	return &batch, nil
}
