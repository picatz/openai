//go:build !wasm

package main

import (
	"cmp"
	"errors"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/responses"
	"github.com/spf13/cobra"
)

var profileName = regexp.MustCompile(`^[a-z][a-z0-9]{0,31}$`)

func (app *application) apiEnv(key string) string { return os.Getenv(app.apiEnvName(key)) }

func (app *application) apiEnvName(key string) string {
	if app.profile != "" {
		return "OPENAI_PROFILE_" + strings.ToUpper(app.profile) + "_" + key
	}
	return "OPENAI_" + key
}

// Only inference commands and their local history share API profiles. Admin,
// Codex and ChatGPT plan credentials belong to independent trust domains.
func (app *application) addProfiles(root *cobra.Command) {
	const help = "Use a named endpoint, credential set and history (OPENAI_PROFILE_NAME_*)"
	root.Flags().String("profile", "", help)
	for _, c := range root.Commands() {
		switch c.Name() {
		case "responses", "chat", "models", "files", "batches", "decisions", "image", "audio", "live", "sessions", "dots", "daemon", "doctor", "storage":
			c.PersistentFlags().String("profile", "", help)
		}
	}
	prepare := root.PersistentPreRunE
	root.PersistentPreRunE = func(cmd *cobra.Command, args []string) error {
		if err := app.selectProfile(cmd); err != nil {
			return err
		}
		if app.profile != "" {
			if err := app.checkProfileEndpoint(); err != nil {
				return err
			}
			app.newClient = app.profileClient
		}
		return prepare(cmd, args)
	}
}

// Select history even when the endpoint is missing. Storage inspection and
// diagnostics must still work with an incomplete profile.
func (app *application) selectProfile(cmd *cobra.Command) error {
	if !cmd.Flags().Changed("profile") {
		return nil
	}
	name, _ := cmd.Flags().GetString("profile")
	if !profileName.MatchString(name) || !filepath.IsLocal(name) {
		return errors.New("use a local profile name of 1–32 lowercase letters and digits starting with a letter")
	}
	if cmd.Flags().Changed("base-url") || cmd.Flags().Changed("chatgpt") {
		return errors.New("--profile cannot be combined with --base-url or --chatgpt")
	}
	app.profile = name
	app.baseURL = app.apiEnv("BASE_URL")
	if !cmd.Root().PersistentFlags().Changed("model") {
		app.model = cmp.Or(app.apiEnv("MODEL"), defaultTextModel)
	}
	if app.historyDir != "" {
		app.historyDir = filepath.Join(app.historyDir, "profiles", name)
	}
	return nil
}

func (app *application) checkProfileEndpoint() error {
	if app.profile == "" {
		return nil
	}
	if !validBaseURL(app.baseURL) {
		return errors.New("set a valid " + app.apiEnvName("BASE_URL"))
	}
	u, _ := url.Parse(app.baseURL)
	if u.Scheme != "https" && u.Hostname() != "localhost" && !net.ParseIP(u.Hostname()).IsLoopback() {
		return errors.New("profiles require HTTPS outside loopback")
	}
	return nil
}

// Build services directly. NewClient would also import unscoped API keys,
// headers, organization and project defaults from the process environment.
func (app *application) profileClient(opts ...option.RequestOption) openai.Client {
	opts = append(opts, option.WithHTTPClient(&http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}))
	if key := app.apiEnv("API_KEY"); key != "" {
		opts = append(opts, option.WithAPIKey(key))
	}
	if org := app.apiEnv("ORG_ID"); org != "" {
		opts = append(opts, option.WithOrganization(org))
	}
	if project := app.apiEnv("PROJECT_ID"); project != "" {
		opts = append(opts, option.WithProject(project))
	}
	return openai.Client{Options: opts,
		Responses: responses.NewResponseService(opts...),
		Chat:      openai.NewChatService(opts...),
		Models:    openai.NewModelService(opts...),
		Files:     openai.NewFileService(opts...),
		Batches:   openai.NewBatchService(opts...),
		Audio:     openai.NewAudioService(opts...),
		Images:    openai.NewImageService(opts...),
		Decisions: openai.NewDecisionService(opts...),
	}
}
