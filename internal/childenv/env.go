// Package childenv keeps credentials for unrelated CLI features out of children.
package childenv

import "strings"

// Filter preserves order and platform-specific entries. It is not a sandbox.
// Callers remain responsible for any other secrets in their environment.
func Filter(env []string) []string {
	clean := make([]string, 0, len(env))
	for _, entry := range env {
		key, _, _ := strings.Cut(entry, "=")
		key = strings.ToUpper(key)
		if strings.HasPrefix(key, "OPENAI_PROFILE_") {
			continue
		}
		switch key {
		case "AGENT_ACCESS_TOKEN", "CHATGPT_ADMIN_KEY", "CHATGPT_DOT_EMAIL", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET":
			continue
		}
		clean = append(clean, entry)
	}
	return clean
}
