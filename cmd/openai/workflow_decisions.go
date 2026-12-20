//go:build !wasm

package main

import (
	"encoding/json/v2"
	"errors"
	"io"
	"os"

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
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	raw, err := io.ReadAll(io.LimitReader(file, workflow.MaxPlanBytes+1))
	if err != nil || len(raw) > workflow.MaxPlanBytes {
		return nil, errors.New("expected a questions file up to 64 KiB")
	}
	var batch decisions.Batch
	if err := json.Unmarshal(raw, &batch, json.RejectUnknownMembers(true)); err != nil {
		return nil, errors.New("invalid questions file; expected a model and questions array")
	}
	tool, err := batch.Tool(&app.client, app.workflowOptions()...)
	if err != nil {
		return nil, err
	}
	tools["decisions"] = tool
	return &batch, nil
}
