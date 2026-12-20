package main

import (
	"errors"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"

	"github.com/spf13/cobra"
)

// Preserve whitespace exactly. An empty pipe should never silently clear a
// copied instruction. Use --instructions= to request that explicitly.
func readInstructions(cmd *cobra.Command, limit int64) (string, error) {
	if cmd.Flags().Changed("instructions") {
		return "", errors.New("choose either --instructions or --instructions-stdin")
	}
	text, err := readBoundedText(cmd.Context(), io.LimitReader(cmd.InOrStdin(), limit+1))
	if err != nil {
		return "", err
	}
	if int64(len(text)) > limit {
		return "", fmt.Errorf("instructions exceed %d bytes", limit)
	}
	if !utf8.ValidString(text) || strings.TrimSpace(text) == "" {
		return "", errors.New("instructions must contain nonblank UTF-8 text")
	}
	return text, nil
}
