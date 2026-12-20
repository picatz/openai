// Command offline runs the installed CLI against a short-lived loopback server.
// The server simulates API responses. No API account or model is needed.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

func main() {
	if err := demo(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func demo() error {
	if len(os.Args) != 2 {
		return errors.New("usage: go run ./examples/offline <path-to-cli>")
	}
	exe, err := filepath.Abs(os.Args[1])
	if err != nil {
		return err
	}
	dir, err := os.MkdirTemp("", "openai-example-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"object":"list","data":[{"id":"demo","owned_by":"offline"}]}`)
	})
	mux.HandleFunc("POST /v1/chat/completions", reply)
	server := httptest.NewServer(mux)
	defer server.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	run := func(args ...string) (string, error) {
		args = append(args, "--profile", "demo")
		fmt.Println("$ openai", strings.Join(args, " "))
		cmd := exec.CommandContext(ctx, exe, args...)
		cmd.Dir = dir
		cmd.Env = []string{
			"HOME=" + dir, "XDG_CONFIG_HOME=" + dir, "APPDATA=" + dir, "USERPROFILE=" + dir,
			"OPENAI_PROFILE_DEMO_BASE_URL=" + server.URL + "/v1/", "OPENAI_PROFILE_DEMO_MODEL=demo",
			"OPENAI_PROFILE_DEMO_API_KEY=offline", "OPENAI_API_KEY=unrelated",
		}
		var out bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = os.Stderr
		err := cmd.Run()
		fmt.Print(out.String())
		return strings.TrimSpace(out.String()), err
	}
	for _, args := range [][]string{{"doctor", "--require", "endpoint"}, {"models", "list"}, {"dots", "create", "editor", "--api", "chat"}} {
		if _, err := run(args...); err != nil {
			return err
		}
	}
	id, err := run("dots", "run", "editor", "Draft", "--then", "Revise")
	if err != nil {
		return err
	}
	defer run("daemon", "stop")
	answer, err := run("dots", "wait", id, "--timeout", "15s")
	if err != nil {
		return err
	}
	if answer != "Turn 2: Revise" {
		return fmt.Errorf("unexpected final answer %q", answer)
	}
	if _, err = run("dots", "show", id, "-o", "json"); err != nil {
		return err
	}
	_, err = run("storage", "inspect", "-o", "json")
	return err
}

func reply(w http.ResponseWriter, r *http.Request) {
	if r.Header.Get("Authorization") != "Bearer offline" {
		http.Error(w, "expected demo credentials", http.StatusUnauthorized)
		return
	}
	var req struct {
		Messages []struct{ Role, Content string }
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil || len(req.Messages) == 0 {
		http.Error(w, "expected chat messages", 400)
		return
	}
	turns := 0
	for _, m := range req.Messages {
		if m.Role == "user" {
			turns++
		}
	}
	text, _ := json.Marshal(fmt.Sprintf("Turn %d: %s", turns, req.Messages[len(req.Messages)-1].Content))
	w.Header().Set("Content-Type", "text/event-stream")
	fmt.Fprintf(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":%s},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", text)
}
