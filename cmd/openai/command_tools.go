package main

import (
	"fmt"

	"github.com/picatz/openai/toolcall"
	"github.com/spf13/cobra"
)

func newToolsCommand() *cobra.Command {
	root := &cobra.Command{Use: "tools", Short: "Read and format Responses function calls offline"}
	root.PersistentPreRunE = offlineFlags
	args := &cobra.Command{Use: "arguments <expected-name>", Short: "Validate one direct function call on stdin and print its argument object", Args: cobra.ExactArgs(1)}
	var expectedID string
	args.Flags().StringVar(&expectedID, "call-id", "", "Require this exact call ID before emitting arguments")
	output := &cobra.Command{Use: "output <call-id>", Short: "Wrap stdin text as a function_call_output item", Args: cobra.ExactArgs(1)}
	run := func(cmd *cobra.Command, argv []string) error {
		raw, err := readBoundedText(cmd.Context(), cmd.InOrStdin())
		if err != nil {
			return err
		}
		var item []byte
		if cmd == args {
			call, err := toolcall.Parse([]byte(raw), argv[0])
			if err != nil {
				return err
			}
			if cmd.Flags().Changed("call-id") && call.ID != expectedID {
				return fmt.Errorf("unexpected function call ID")
			}
			item = call.Arguments
		} else {
			item, err = toolcall.Output(argv[0], raw)
			if err != nil {
				return err
			}
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), string(item))
		return err
	}
	args.RunE = run
	output.RunE = run
	root.AddCommand(args, output)
	return root
}
