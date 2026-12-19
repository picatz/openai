//go:build !wasm

package main

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/charmbracelet/glamour"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/spf13/cobra"
)

func newImageCommand(app *application) *cobra.Command {
	var model, quality, style, size string
	var n int64
	imageCommand := &cobra.Command{
		Use:   "image <prompt>",
		Short: "Generate images and print URLs or JSON",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if strings.TrimSpace(model) == "" {
				return fmt.Errorf("image model must not be empty")
			}
			if n < 1 {
				return fmt.Errorf("number of images must be positive")
			}
			if strings.HasPrefix(model, "gpt-image-") && style != "" {
				return fmt.Errorf("GPT Image does not support --style, describe the style in the prompt")
			}
			params := openai.ImageGenerateParams{
				Prompt:  args[0],
				Model:   model,
				N:       param.NewOpt(n),
				Quality: openai.ImageGenerateParamsQuality(quality),
				Style:   openai.ImageGenerateParamsStyle(style),
				Size:    openai.ImageGenerateParamsSize(size),
			}
			if model == openai.ImageModelDallE3 {
				if !cmd.Flags().Changed("quality") {
					params.Quality = "hd"
				}
				if !cmd.Flags().Changed("style") {
					params.Style = "vivid"
				}
				if !cmd.Flags().Changed("size") {
					params.Size = "1792x1024"
				}
			}

			resp, err := app.client.Images.Generate(cmd.Context(), params)
			if err != nil {
				return err
			}

			if len(resp.Data) == 0 {
				return fmt.Errorf("image generation returned no images")
			}
			if app.output == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(json.RawMessage(resp.RawJSON()))
			}
			for _, data := range resp.Data {
				if data.RevisedPrompt != "" {
					rp, err := glamour.Render(data.RevisedPrompt, "dark")
					if err != nil {
						return err
					}
					if _, err := fmt.Fprintln(cmd.OutOrStdout(), rp); err != nil {
						return err
					}
				}

				url := data.URL
				if url == "" {
					if data.B64JSON == "" {
						return fmt.Errorf("image response has neither a URL nor base64 data")
					}
					format := string(resp.OutputFormat)
					if format == "" {
						format = "png"
					}
					url = "data:image/" + format + ";base64," + data.B64JSON
				}
				if _, err := fmt.Fprintln(cmd.OutOrStdout(), url); err != nil {
					return err
				}
			}

			return nil
		},
	}

	imageCommand.Flags().StringVar(&quality, "quality", "", "Image quality (model default)")
	imageCommand.Flags().StringVar(&style, "style", "", "Image style (legacy providers only)")
	imageCommand.Flags().StringVar(&model, "model", openai.ImageModelGPTImage2, "Image model")
	imageCommand.Flags().StringVar(&size, "size", "", "Image size (model default)")
	imageCommand.Flags().Int64Var(&n, "n", 1, "Number of images to generate")

	return imageCommand
}
