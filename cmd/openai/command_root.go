package main

import (
	"cmp"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/spf13/cobra"
)

const defaultTextModel = "gpt-4o"

type application struct {
	profile     string
	newClient   func(...option.RequestOption) openai.Client
	plan        bool
	legacy      bool
	temporary   bool
	historyDir  string
	historyRoot string // before account-specific history is selected
	sessionID   string
	client      openai.Client
	model       string
	baseURL     string
	timeout     time.Duration
	output      string
	stream      bool
	webSearch   bool
}

// newRootCommand constructs independent command trees. SDK environment defaults
// (API key, organization, project, base URL) also configure Live's separate client.
func newRootCommand(options ...option.RequestOption) *cobra.Command {
	app := &application{newClient: openai.NewClient, model: cmp.Or(os.Getenv("OPENAI_MODEL"), defaultTextModel),
		baseURL: cmp.Or(os.Getenv("OPENAI_BASE_URL"), os.Getenv("OPENAI_API_URL"))}
	root := &cobra.Command{
		Use: "openai [-- prompt]", Args: explicitPrompt, Short: "OpenAI CLI", SilenceUsage: true, SilenceErrors: true,
		PersistentPreRunE: func(cmd *cobra.Command, args []string) error {
			if app.legacy && cmd.Name() != "live" {
				return fmt.Errorf("--legacy was retired; use chat or responses and see tools/pebble-export for history recovery")
			}
			if app.temporary && app.sessionID != "" {
				return fmt.Errorf("--temporary and --session cannot be combined")
			}
			if app.timeout < 0 {
				return fmt.Errorf("timeout must not be negative")
			}
			if app.model == "" {
				return fmt.Errorf("model must not be empty")
			}
			if app.output != "text" && app.output != "json" {
				return fmt.Errorf("output must be text or json")
			}
			opts := app.platformOptions(cmd)
			if cmd.Parent() != nil && (cmd.Parent().Name() == "files" || cmd.Parent().Name() == "batches") && cmd.Parent().Parent() == cmd.Root() {
				opts = append(opts, option.WithHTTPClient(&http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}))
			}
			if app.baseURL != "" {
				if !validBaseURL(app.baseURL) {
					return fmt.Errorf("base URL must be an HTTP(S) URL without credentials, query, or fragment")
				}
				opts = append(opts, option.WithBaseURL(app.baseURL))
			}
			if app.timeout > 0 {
				opts = append(opts, option.WithRequestTimeout(app.timeout))
			}
			if cmd.Flags().Changed("chatgpt") {
				return app.usePlan(cmd)
			}
			app.client = app.newClient(append(opts, options...)...)
			return nil
		},
		RunE: app.runResponses,
	}
	root.PersistentFlags().Bool("json-errors", false, "Emit a redacted error category and exit code on stderr")
	root.PersistentFlags().StringVar(&app.model, "model", app.model, "Text model (OPENAI_MODEL)")
	root.PersistentFlags().StringVar(&app.baseURL, "base-url", app.baseURL, "API base URL (OPENAI_BASE_URL; legacy OPENAI_API_URL)")
	root.PersistentFlags().DurationVar(&app.timeout, "timeout", 2*time.Minute, "HTTP API request timeout (0 disables; Live uses --duration)")
	root.PersistentFlags().StringVarP(&app.output, "output", "o", "text", "Output format: text or json")
	root.PersistentFlags().BoolVar(&app.stream, "stream", false, "Stream response text; JSON emits one completed response")
	root.PersistentFlags().BoolVar(&app.webSearch, "web-search", false, "Enable the Responses web search tool")
	build := currentBuild()
	root.Version = build.String()
	root.SetVersionTemplate("{{.Version}}\n")
	root.AddCommand(newVersionCommand(build))
	root.AddCommand(newModelsCommand(app), newRemoteFilesCommand(app), newBatchesCommand(app), newToolsCommand())
	app.addCommands(root)
	organizeHelp(root)
	return root
}

func validBaseURL(raw string) bool {
	u, err := url.Parse(raw)
	return err == nil && u.Hostname() != "" && (u.Scheme == "https" || u.Scheme == "http") && u.User == nil && u.RawQuery == "" && !u.ForceQuery && u.Fragment == ""
}

// Pure local commands override the root's client setup. Invalid environment
// defaults are irrelevant, but reject explicit options we cannot honor.
func offlineFlags(cmd *cobra.Command, _ []string) error {
	for _, name := range []string{"profile", "base-url", "model", "web-search", "stream", "session", "legacy", "temporary", "timeout", "history-dir"} {
		if cmd.Flags().Changed(name) {
			return fmt.Errorf("--%s is unsupported for %s", name, cmd.CommandPath())
		}
	}
	format, _ := cmd.Flags().GetString("output")
	if format != "text" && format != "json" {
		return fmt.Errorf("output must be text or json")
	}
	return nil
}

// A command group cannot distinguish a typo from free-form text. Require an
// explicit boundary before sending positional input to the model.
func explicitPrompt(cmd *cobra.Command, args []string) error {
	if len(args) == 0 || cmd.ArgsLenAtDash() == 0 || len(args) == 1 && args[0] == "-" {
		return nil
	}
	if cmd == cmd.Root() && args[0] == "workflow" {
		return fmt.Errorf("workflow was removed; use tools, computer or decisions directly")
	}
	return usageError{fmt.Errorf("unknown command, see %s --help or use openai responses create or -- before a prompt", cmd.CommandPath())}
}
