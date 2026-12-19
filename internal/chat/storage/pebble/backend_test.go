package pebble_test

import (
	"context"
	"testing"

	"github.com/cockroachdb/pebble"
	"github.com/cockroachdb/pebble/vfs"
	"github.com/openai/openai-go/v3"
	"github.com/picatz/openai/internal/chat/storage"
	backendPebble "github.com/picatz/openai/internal/chat/storage/pebble"
	"github.com/picatz/openai/internal/chat/storage/tests"
)

func TestBackend_dir(t *testing.T) {
	b, err := backendPebble.NewBackend(t.TempDir(), nil, &storage.JSONCodec[string, string]{})
	if err != nil {
		t.Fatal(err)
	}
	if b == nil {
		t.Fatal("nil b")
	}
	// t.Context is canceled before cleanup; Close currently ignores its context.
	t.Cleanup(func() {
		if err := b.Close(context.Background()); err != nil {
			t.Errorf("close backend: %v", err)
		}
	})

	tests.BackendSuite(t, b)
}

func TestBackend_mem_vfs(t *testing.T) {
	opts := &pebble.Options{
		FS: vfs.NewMem(),
	}

	b, err := backendPebble.NewBackend("", opts, &storage.JSONCodec[string, string]{})
	if err != nil {
		t.Fatal(err)
	}
	if b == nil {
		t.Fatal("nil b")
	}
	// t.Context is canceled before cleanup; Close currently ignores its context.
	t.Cleanup(func() {
		if err := b.Close(context.Background()); err != nil {
			t.Errorf("close backend: %v", err)
		}
	})

	tests.BackendSuite(t, b)
}

func TestBackend_mem_vfs_openai_chat_messages(t *testing.T) {
	codec := &storage.JSONCodec[string, openai.ChatCompletionMessage]{}

	opts := &pebble.Options{
		FS: vfs.NewMem(),
	}

	b, err := backendPebble.NewBackend("", opts, codec)
	if err != nil {
		t.Fatal(err)
	}
	if b == nil {
		t.Fatal("nil b")
	}
	// t.Context is canceled before cleanup; Close currently ignores its context.
	t.Cleanup(func() {
		if err := b.Close(context.Background()); err != nil {
			t.Errorf("close backend: %v", err)
		}
	})

	tests.MessageBackendSuite(t, b)
}
