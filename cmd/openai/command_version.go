package main

import (
	"encoding/json"
	"fmt"
	"runtime"
	"runtime/debug"

	"github.com/spf13/cobra"
)

type buildDetails struct {
	Module   string `json:"module"`
	Version  string `json:"version"`
	Revision string `json:"revision,omitempty"`
	Modified bool   `json:"modified"`
	Go       string `json:"go"`
	OS       string `json:"os"`
	Arch     string `json:"arch"`
}

func currentBuild() buildDetails {
	b := buildDetails{Module: "github.com/picatz/openai", Version: "(devel)", Go: runtime.Version(), OS: runtime.GOOS, Arch: runtime.GOARCH}
	if info, ok := debug.ReadBuildInfo(); ok {
		if info.Main.Version != "" {
			b.Version = info.Main.Version
		}
		for _, s := range info.Settings {
			switch s.Key {
			case "vcs.revision":
				b.Revision = s.Value
			case "vcs.modified":
				b.Modified = s.Value == "true"
			}
		}
	}
	return b
}

func (b buildDetails) String() string {
	version := b.Version
	if b.Revision != "" {
		version += " " + b.Revision[:min(12, len(b.Revision))]
	}
	if b.Modified {
		version += " (modified)"
	}
	return fmt.Sprintf("%s %s %s %s/%s", b.Module, version, b.Go, b.OS, b.Arch)
}

func newVersionCommand(b buildDetails) *cobra.Command {
	return &cobra.Command{Use: "version", Short: "Identify this CLI build and platform", Args: cobra.NoArgs, PersistentPreRunE: offlineFlags,
		RunE: func(cmd *cobra.Command, _ []string) error {
			format, _ := cmd.Flags().GetString("output")
			if format == "json" {
				return json.NewEncoder(cmd.OutOrStdout()).Encode(b)
			}
			_, err := fmt.Fprintln(cmd.OutOrStdout(), b)
			return err
		}}
}
