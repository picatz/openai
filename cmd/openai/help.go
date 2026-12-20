package main

import (
	"slices"
	"strings"

	"github.com/spf13/cobra"
)

// Build help from the commands available on this platform. Keep Cobra's
// built-in templates, flag handling and shell completion.
func organizeHelp(root *cobra.Command) {
	root.Short = "OpenAI CLI from github.com/picatz/openai"
	root.Example = `  openai -- "Explain Go contexts"
  openai responses create --stream "Review this approach"
  openai models list -o json`
	for _, group := range []struct{ id, title, names string }{
		{"generate", "Chat and generation", "responses chat decisions audio image live"},
		{"local", "Local conversations and storage", "sessions dots storage daemon"},
		{"remote", "API resources", "models files batches"},
		{"agents", "Agents and tools", "codex tools computer webhooks"},
		{"admin", "Administration", "org workspace"},
		{"setup", "Setup and help", "auth doctor version"},
	} {
		added := false
		names := strings.Fields(group.names)
		for _, cmd := range root.Commands() {
			if cmd.Hidden || !slices.Contains(names, cmd.Name()) {
				continue
			}
			if !added {
				root.AddGroup(&cobra.Group{ID: group.id, Title: group.title})
				added = true
			}
			cmd.GroupID = group.id
		}
	}
	root.SetHelpCommandGroupID("setup")
	root.SetCompletionCommandGroupID("setup")
}
