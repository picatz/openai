//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"text/tabwriter"

	"github.com/picatz/openai/internal/chatgpt"
	"github.com/spf13/cobra"
)

type diagnostic struct {
	Name    string `json:"name"`
	Status  string `json:"status"`
	Message string `json:"message"`
}

func newDoctorCommand(app *application) *cobra.Command {
	var require []string
	cmd := &cobra.Command{
		Use: "doctor", Short: "Check local configuration offline without printing credentials or paths", Args: cobra.NoArgs,
		// Inspect broken configurations too. Do not construct an API client.
		PersistentPreRunE: func(cmd *cobra.Command, _ []string) error {
			if app.output != "text" && app.output != "json" {
				return errors.New("output must be text or json")
			}
			for _, flag := range []string{"legacy", "temporary", "stream", "session", "web-search", "timeout"} {
				if cmd.Flags().Changed(flag) {
					return fmt.Errorf("--%s is not supported by doctor", flag)
				}
			}
			return app.selectProfile(cmd)
		},
		RunE: func(cmd *cobra.Command, _ []string) error {
			checks := app.diagnostics()
			for _, name := range require {
				found := false
				for i, c := range checks {
					if c.Name == name {
						found = true
						if c.Status != "ok" {
							checks[i].Status = "error"
						}
					}
				}
				if !found {
					return fmt.Errorf("unknown check %q", name)
				}
			}
			ok := true
			for _, c := range checks {
				if c.Status == "error" {
					ok = false
				}
			}
			if app.output == "json" {
				if err := json.NewEncoder(cmd.OutOrStdout()).Encode(struct {
					OK     bool         `json:"ok"`
					Checks []diagnostic `json:"checks"`
				}{ok, checks}); err != nil {
					return err
				}
			} else {
				w := tabwriter.NewWriter(cmd.OutOrStdout(), 0, 0, 2, ' ', 0)
				for _, c := range checks {
					if _, err := fmt.Fprintf(w, "%s\t%s\t%s\n", c.Status, c.Name, c.Message); err != nil {
						return err
					}
				}
				if err := w.Flush(); err != nil {
					return err
				}
			}
			if !ok {
				return errors.New("diagnostic checks failed")
			}
			return nil
		}}
	cmd.Flags().StringSliceVar(&require, "require", nil, "Fail unless the named checks pass (api-key, chatgpt, codex, history, endpoint, model)")
	return cmd
}

func (app *application) diagnostics() []diagnostic {
	checks := []diagnostic{{"platform", "ok", runtime.GOOS + "/" + runtime.GOARCH + " " + runtime.Version()}}
	add := func(name, status, message string) { checks = append(checks, diagnostic{name, status, message}) }
	switch err := app.checkProfileEndpoint(); {
	case err != nil:
		add("endpoint", "error", err.Error())
	case !validBaseURL(app.endpoint()):
		add("endpoint", "error", "Use an HTTP(S) base URL without credentials, query or fragment.")
	case app.endpoint() == "https://api.openai.com/v1/":
		add("endpoint", "ok", "Standard OpenAI endpoint.")
	default:
		u, _ := url.Parse(app.endpoint())
		host := u.Hostname()
		if u.Scheme == "http" && host != "localhost" && !net.ParseIP(host).IsLoopback() {
			add("endpoint", "warning", "Remote HTTP can expose credentials. Use HTTPS.")
		} else {
			add("endpoint", "ok", "Custom endpoint. Check that credentials belong to it.")
		}
	}
	if strings.TrimSpace(app.model) == "" {
		add("model", "error", "Select a model with --model.")
	} else {
		add("model", "ok", "Model selected. Availability unverified.")
	}
	keyName := app.apiEnvName("API_KEY")
	if strings.TrimSpace(app.apiEnv("API_KEY")) != "" {
		add("api-key", "ok", keyName+" set. Validity unverified.")
	} else {
		add("api-key", "optional", "Set "+keyName+" for API access.")
	}
	dir, err := chatgpt.Directory()
	ready := false
	if err == nil {
		var accounts []chatgpt.Status
		accounts, err = chatgpt.List(dir)
		for _, a := range accounts {
			ready = ready || a.PlanAccess
		}
	}
	switch {
	case err != nil:
		add("chatgpt", "warning", "Cannot read local account state. Check auth status.")
	case ready:
		add("chatgpt", "ok", "Local plan grant found. Validity unverified.")
	default:
		add("chatgpt", "optional", "Use auth login for eligible ChatGPT plans.")
	}
	if _, err := exec.LookPath("codex"); err == nil {
		add("codex", "ok", "Executable found on PATH.")
	} else {
		add("codex", "optional", "Install Codex to use the workspace.")
	}
	info, err := os.Lstat(app.historyDir)
	switch {
	case app.historyDir == "":
		add("history", "warning", "Set --history-dir to save conversations.")
	case errors.Is(err, os.ErrNotExist):
		add("history", "optional", "History directory has not been created.")
	case err != nil || !info.IsDir():
		add("history", "error", "Select an accessible history directory without a symlink.")
	case runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0:
		add("history", "warning", "Restrict history directory access to its owner.")
	default:
		add("history", "ok", "History directory found. Write access untested.")
	}
	return checks
}
