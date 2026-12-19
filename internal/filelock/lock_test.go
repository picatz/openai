package filelock

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"
)

func TestLock(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lock")
	f, err := Try(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := Try(path); !errors.Is(err, ErrBusy) {
		t.Fatalf("second lock: %v", err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	if _, err := Acquire(ctx, path); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	again, err := Try(path)
	if err != nil {
		t.Fatal(err)
	}
	again.Close()
}

func TestProcessExit(t *testing.T) {
	if path := os.Getenv("OPENAI_TEST_LOCK_PATH"); path != "" {
		f, err := Try(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		os.Exit(0) // Exit skips deferred cleanup.
	}
	path := filepath.Join(t.TempDir(), "lock")
	child := exec.CommandContext(t.Context(), os.Args[0], "-test.run=^TestProcessExit$")
	child.Env = append(os.Environ(), "OPENAI_TEST_LOCK_PATH="+path)
	if out, err := child.CombinedOutput(); err != nil {
		t.Fatalf("%s: %v", out, err)
	}
	f, err := Try(path)
	if err != nil {
		t.Fatal(err)
	}
	f.Close()
}
