//go:build browser

package browser_test

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"syscall"
	"testing"
	"time"
)

// TestBrowser runs the public demo against a clean, temporary Chrome profile.
func TestBrowser(t *testing.T) {
	result := make(chan string, 1)
	mux := http.NewServeMux()
	mux.Handle("GET /", http.FileServer(http.Dir(".")))
	mux.HandleFunc("POST /result/{status}", func(w http.ResponseWriter, r *http.Request) {
		select {
		case result <- r.PathValue("status"):
		default:
		}
		w.WriteHeader(http.StatusNoContent)
	})
	server := httptest.NewServer(mux)
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	defer cancel()
	chrome := os.Getenv("CHROME_BIN")
	if chrome == "" {
		chrome = "google-chrome"
	}
	cmd := exec.CommandContext(ctx, chrome, "--headless", "--no-first-run", "--disable-background-networking", "--user-data-dir="+t.TempDir(), server.URL+"/?test")
	// Capture through a pipe so Wait also waits for browser helpers to close it.
	var log bytes.Buffer
	cmd.Stderr = &log
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = 5 * time.Second
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case status := <-result:
		cancel()
		<-done
		if status != "passed" {
			t.Fatalf("browser check %s", status)
		}
	case err := <-done:
		t.Fatalf("browser exited before reporting a result: %v\n%s", err, log.String())
	}
}
