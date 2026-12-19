package pebble_test

import (
	"context"
	"testing"

	"github.com/cockroachdb/pebble/v2"
	"github.com/cockroachdb/pebble/v2/vfs"
	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/chat/storage"
	backendPebble "github.com/picatz/openai/internal/chat/storage/pebble"
	"github.com/picatz/openai/internal/chat/storage/tests"
)

func openBackend[V any](t *testing.T, dir string, opts *pebble.Options) *backendPebble.Backend[string, V] {
	t.Helper()
	b, err := backendPebble.NewBackend(dir, opts, &storage.JSONCodec[string, V]{})
	if err != nil {
		t.Fatalf("open Pebble backend: %v", err)
	}
	if b == nil {
		t.Fatal("NewBackend returned nil without an error")
	}
	t.Cleanup(func() {
		if err := b.Close(context.Background()); err != nil {
			t.Errorf("close Pebble backend: %v", err)
		}
	})
	return b
}

func TestBackendDirectory(t *testing.T) {
	tests.BackendSuite(t, openBackend[string](t, t.TempDir(), nil))
}

func TestBackendMemory(t *testing.T) {
	tests.BackendSuite(t, openBackend[string](t, "", &pebble.Options{FS: vfs.NewMem()}))
}

func TestBackendMessages(t *testing.T) {
	b := openBackend[openai.ChatCompletionMessage](t, "", &pebble.Options{FS: vfs.NewMem()})
	tests.MessageBackendSuite(t, b)
}
