//go:build !wasm

package main

import (
	"errors"
	"fmt"
	"net/http"
	"os"

	"github.com/openai/openai-go/v3/auth"
	"github.com/picatz/openai/workload"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

func newWorkloadCommand(transport http.RoundTripper) *cobra.Command {
	var cfg workload.Config
	var kind string
	cmd := &cobra.Command{Use: "workload-token", Short: "Exchange a projected identity from stdin for a short-lived API token on stdout", Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			in, out := cmd.InOrStdin(), cmd.OutOrStdout()
			if f, ok := in.(*os.File); ok && term.IsTerminal(int(f.Fd())) {
				return errors.New("provide a projected subject token on stdin")
			}
			if f, ok := out.(*os.File); ok && term.IsTerminal(int(f.Fd())) {
				return errors.New("refusing to print a credential to a terminal; pipe stdout to a trusted consumer")
			}
			cfg.Transport = transport
			cfg.SubjectType = auth.SubjectTokenType(kind)
			token, err := cfg.Exchange(cmd.Context(), in)
			if err != nil {
				return err
			}
			_, err = fmt.Fprintln(out, token)
			return err
		}}
	cmd.Flags().StringVar(&cfg.IdentityProviderID, "identity-provider", "", "Enrolled OpenAI identity provider ID")
	cmd.Flags().StringVar(&cfg.ServiceAccountID, "service-account", "", "Target OpenAI service account ID")
	cmd.Flags().StringVar(&kind, "subject-type", "", "Token type from your issuer (id or jwt)")
	return cmd
}
