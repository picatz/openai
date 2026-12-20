//go:build !wasm

package main

import (
	"bufio"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/picatz/openai/internal/childenv"
	"github.com/picatz/openai/internal/dotrun"
	"github.com/spf13/cobra"
)

// Re-exec this binary directly with no controlling terminal. Only a fixed
// startup acknowledgement crosses the pipe. Prompts never appear in argv.
func (app *application) launchWorker(cmd *cobra.Command, q *dotrun.Queue, drain bool) error {
	active, err := q.Active(cmd.Context())
	if err != nil {
		return err
	}
	if active {
		if drain {
			return nil
		}
		return dotrun.ErrRunning
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	history, err := filepath.Abs(app.historyRoot)
	if err != nil {
		return err
	}
	args := []string{"daemon", "serve", "--notify-ready", "--history-dir", history}
	if drain {
		args = append(args, "--drain")
	}
	if app.plan {
		name, _ := cmd.Flags().GetString("chatgpt")
		args = append(args, "--chatgpt", name)
	}
	child := exec.Command(exe, args...)
	if err := detach(child); err != nil {
		return err
	}
	child.Env = app.workerEnv(os.Environ())
	reader, writer, err := os.Pipe()
	if err != nil {
		return err
	}
	defer reader.Close()
	child.Stdout = writer
	err = child.Start()
	writer.Close()
	if err != nil {
		return err
	}
	defer child.Process.Release()
	ready := make(chan string, 1)
	go func() {
		line, _ := bufio.NewReader(reader).ReadString('\n')
		ready <- line
	}()
	select {
	case <-cmd.Context().Done():
		return cmd.Context().Err()
	case <-time.After(10 * time.Second):
		return errors.New("daemon startup unconfirmed; check daemon status")
	case line := <-ready:
		switch line {
		case "ready\n":
			return nil
		case "busy\n":
			if drain {
				return nil
			}
			return dotrun.ErrRunning
		default:
			return fmt.Errorf("worker exited during startup; run %s daemon serve for details", cmd.Root().Name())
		}
	}
}

// A detached worker can outlive its parent shell. Drop unrelated OpenAI
// credentials even when they were exported for another command.
func (app *application) workerEnv(env []string) []string {
	child := make([]string, 0, len(env)+1)
	for _, entry := range childenv.Filter(env) {
		key, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(strings.ToUpper(key), "OPENAI_PROFILE_") {
			continue
		}
		switch strings.ToUpper(key) {
		case "OPENAI_BASE_URL", "OPENAI_API_URL":
			continue
		case "OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS":
			if app.plan || app.profile != "" {
				continue
			}
		}
		child = append(child, entry)
	}
	if app.profile != "" {
		for _, key := range []string{"API_KEY", "ORG_ID", "PROJECT_ID"} {
			if value := app.apiEnv(key); value != "" {
				child = append(child, "OPENAI_"+key+"="+value)
			}
		}
	}
	return append(child, "OPENAI_BASE_URL="+app.endpoint())
}
