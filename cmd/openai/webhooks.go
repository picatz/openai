//go:build !wasm

package main

import (
	"encoding/json/jsontext"
	"errors"
	"io"
	"net/http"
	"os"

	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/webhooks"
	"github.com/spf13/cobra"
)

func newWebhooksCommand() *cobra.Command {
	group := &cobra.Command{Use: "webhooks", Short: "Check incoming API webhooks offline", PersistentPreRunE: offlineFlags}
	group.AddCommand(&cobra.Command{Use: "verify", Short: "Verify raw stdin and emit only authenticated JSON", Long: "Provide OPENAI_WEBHOOK_SECRET and map the three webhook headers into OPENAI_WEBHOOK_ID, OPENAI_WEBHOOK_TIMESTAMP and OPENAI_WEBHOOK_SIGNATURE. Pipe the original body unchanged. Deduplicate verified deliveries by webhook ID.", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		secret := os.Getenv("OPENAI_WEBHOOK_SECRET")
		if secret == "" {
			return errors.New("set OPENAI_WEBHOOK_SECRET for this webhook endpoint")
		}
		headers := make(http.Header)
		headers.Set("Webhook-Id", os.Getenv("OPENAI_WEBHOOK_ID"))
		headers.Set("Webhook-Timestamp", os.Getenv("OPENAI_WEBHOOK_TIMESTAMP"))
		headers.Set("Webhook-Signature", os.Getenv("OPENAI_WEBHOOK_SIGNATURE"))
		raw, err := readBoundedText(cmd.Context(), cmd.InOrStdin())
		if err != nil {
			return err
		}
		service := webhooks.NewWebhookService(option.WithWebhookSecret(secret))
		body := jsontext.Value(raw)
		if service.VerifySignature(body, headers) != nil {
			return errors.New("webhook verification failed, check the secret, headers, timestamp and original body")
		}
		if body.Kind() != '{' || !body.IsValid() {
			return errors.New("expected one JSON object in the verified webhook")
		}
		_, err = io.WriteString(cmd.OutOrStdout(), raw)
		return err
	}})
	return group
}
