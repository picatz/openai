package childenv

import (
	"slices"
	"testing"
)

func TestFilter(t *testing.T) {
	keep := []string{"=C:=C:\\dir", "PATH=/bin", "CODEX_API_KEY=selected", "OPENAI_API_KEY=api", "OPENAI_BASE_URL=https://example.test", "OTHER=x=y"}
	env := append(slices.Clone(keep), "OPENAI_PROFILE_DEV_API_KEY=private", "openai_profile_prod_org_id=private", "OpenAI_Admin_Key=private", "CHATGPT_ADMIN_KEY=private", "AGENT_ACCESS_TOKEN=private", "CHATGPT_DOT_EMAIL=private", "OPENAI_WEBHOOK_SECRET=private")
	if !slices.Equal(Filter(env), keep) {
		t.Fatal("unexpected child environment")
	}
}
