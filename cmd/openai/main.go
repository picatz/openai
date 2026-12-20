package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"syscall"

	"github.com/openai/openai-go/v3"
	"github.com/spf13/cobra"
)

func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	code := run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	cancel()
	os.Exit(code)
}

// run keeps process exit and diagnostics testable without a real API or terminal.
func run(ctx context.Context, args []string, in io.Reader, out, errOut io.Writer) int {
	cmd := newRootCommand()
	cmd.SetFlagErrorFunc(func(_ *cobra.Command, err error) error { return usageError{err} })
	cmd.SetArgs(args)
	cmd.SetIn(in)
	cmd.SetOut(out)
	cmd.SetErr(errOut)
	if err := cmd.ExecuteContext(ctx); err != nil {
		if flag, _ := cmd.PersistentFlags().GetBool("json-errors"); flag {
			category, code := errorCategory(err)
			_ = json.NewEncoder(errOut).Encode(struct {
				Error string `json:"error"`
				Exit  int    `json:"exit"`
			}{category, code})
			return code
		}
		fmt.Fprintln(errOut, "openai:", err)
		if errors.Is(err, context.Canceled) {
			return 130
		}
		return 1
	}
	return 0
}

type usageError struct{ error }

func errorCategory(err error) (string, int) {
	var api *openai.Error
	var usage usageError
	var network net.Error
	switch {
	case errors.Is(err, context.Canceled):
		return "canceled", 130
	case errors.Is(err, context.DeadlineExceeded) || errors.As(err, &network) && network.Timeout():
		return "timeout", 124
	case errors.As(err, &usage):
		return "usage", 2
	case errors.As(err, &api):
		switch api.StatusCode {
		case 401:
			return "authentication", 3
		case 403:
			return "permission", 4
		case 429:
			return "rate_limit", 5
		}
		return "api", 6
	}
	return "failure", 1
}
