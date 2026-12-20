//go:build !wasm

package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	"os"

	"github.com/picatz/openai/computer"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

func newComputerCommand() *cobra.Command {
	root := &cobra.Command{Use: "computer", Short: "Prepare Responses screenshots offline from a reviewed PNG"}
	root.PersistentPreRunE = offlineFlags
	var frame, digest string
	observe := &cobra.Command{Use: "observe", Short: "Answer one screenshot call from stdin with a specific reviewed PNG", Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			if f, ok := cmd.OutOrStdout().(*os.File); ok && term.IsTerminal(int(f.Fd())) {
				return errors.New("redirect sensitive screenshot output to a trusted destination")
			}
			actual, capture, err := readFrame(frame)
			if err != nil {
				return err
			}
			if digest != actual {
				return errors.New("PNG does not match --sha256; review the frame before using it")
			}
			raw, err := readPrompt(cmd.Context(), cmd.InOrStdin(), nil)
			if err != nil {
				return err
			}
			grant := computer.NewObservation(func(context.Context, string) bool { return digest == actual }, func(context.Context) (image.Image, error) { return capture() })
			item, err := grant.ObserveJSON(cmd.Context(), []byte(raw))
			if err != nil {
				return err
			}
			_, err = fmt.Fprintln(cmd.OutOrStdout(), string(item))
			return err
		}}
	observe.Flags().StringVar(&frame, "frame", "", "Redacted PNG from an isolated display")
	observe.Flags().StringVar(&digest, "sha256", "", "Expected lowercase SHA-256 of the reviewed PNG")
	observe.MarkFlagRequired("frame")
	observe.MarkFlagRequired("sha256")
	root.AddCommand(observe)
	return root
}
