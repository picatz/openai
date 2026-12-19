//go:build !wasm

package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"mime"
	"mime/quotedprintable"
	"net/mail"
	"os"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/spf13/cobra"
)

// This is an owner contact channel. The admin API does not send Dot messages.
func newDotDraftCommand(app *application) *cobra.Command {
	var to, subject string
	cmd := &cobra.Command{Use: "draft [message]", Short: "Write an unsent email to your personal Dot (.eml or JSON)", Args: cobra.ArbitraryArgs,
		RunE: func(cmd *cobra.Command, args []string) error {
			if cmd.Flags().Changed("workspace") {
				return errors.New("draft uses your connected Dot email, not a workspace ID")
			}
			if !cmd.Flags().Changed("to") {
				to = os.Getenv("CHATGPT_DOT_EMAIL")
			}
			if !dotMailbox(to) {
				return errors.New("provide a single connected dotmail.com address with --to or CHATGPT_DOT_EMAIL")
			}
			if len(subject) > 160 || strings.TrimSpace(subject) == "" || !utf8.ValidString(subject) || strings.IndexFunc(subject, unicode.IsControl) >= 0 {
				return errors.New("use a single-line subject up to 160 bytes")
			}
			if _, _, tty := terminalFiles(cmd); tty && len(args) == 0 {
				return errors.New("include a message or pipe it on stdin")
			}
			body, err := readPrompt(cmd.Context(), cmd.InOrStdin(), args)
			if err != nil {
				return err
			}
			if !utf8.ValidString(body) || strings.ContainsRune(body, 0) {
				return errors.New("expected a UTF-8 text message")
			}
			w := cmd.OutOrStdout()
			if app.output == "json" {
				return json.NewEncoder(w).Encode(map[string]string{"to": to, "subject": subject, "body": body})
			}
			if _, err := fmt.Fprintf(w, "X-Unsent: 1\r\nTo: %s\r\nSubject: %s\r\nMIME-Version: 1.0\r\nContent-Type: text/plain; charset=UTF-8\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n", to, mime.QEncoding.Encode("utf-8", subject)); err != nil {
				return err
			}
			qp := quotedprintable.NewWriter(w)
			if _, err := qp.Write([]byte(body)); err != nil {
				return err
			}
			return qp.Close()
		}}
	cmd.Flags().StringVar(&to, "to", "", "Connected Dot email (CHATGPT_DOT_EMAIL)")
	cmd.Flags().StringVar(&subject, "subject", "Task for my Dot", "Email subject")
	return cmd
}

func dotMailbox(value string) bool {
	if len(value) > 254 || strings.IndexFunc(value, func(r rune) bool { return r < 33 || r > 126 }) >= 0 {
		return false
	}
	addr, err := mail.ParseAddress(value)
	if err != nil || addr.Address != value || addr.Name != "" {
		return false
	}
	_, domain, _ := strings.Cut(strings.ToLower(value), "@")
	if domain != "dotmail.com" && !strings.HasSuffix(domain, ".dotmail.com") {
		return false
	}
	for label := range strings.SplitSeq(domain, ".") {
		if len(label) < 1 || len(label) > 63 || label[0] == '-' || label[len(label)-1] == '-' {
			return false
		}
		for _, c := range label {
			if !(c >= 'a' && c <= 'z' || c >= '0' && c <= '9' || c == '-') {
				return false
			}
		}
	}
	return true
}
