package chat_test

import (
	"bytes"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/cockroachdb/pebble/v2"
	"github.com/cockroachdb/pebble/v2/vfs"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/picatz/openai/internal/chat"
	"github.com/picatz/openai/internal/chat/storage"
	pebbleStorage "github.com/picatz/openai/internal/chat/storage/pebble"
)

func TestChatSession(t *testing.T) {
	var (
		client = openai.NewClient(option.WithAPIKey("test-key"), option.WithBaseURL("https://synthetic.invalid/v1/"), option.WithHTTPClient(&http.Client{Transport: fakeChatTransport{t}}), option.WithMaxRetries(0))
		input  = bytes.NewBuffer(nil)
		output = bytes.NewBuffer(nil)
	)

	typeInTerminal := func(s string) {
		for line := range strings.Lines(s) {
			n, err := input.WriteString(line + "\r\n")
			if err != nil {
				t.Fatal(err)
			}
			if n != len(line)+2 {
				t.Fatalf("wrote %d bytes, want %d", n, len(line)+2)
			}
		}
	}

	pebbleOptions := &pebble.Options{
		FS: vfs.NewMem(),
	}

	codec := &storage.JSONCodec[string, chat.ReqRespPair]{}

	memBackend, err := pebbleStorage.NewBackend("", pebbleOptions, codec)
	if err != nil {
		t.Fatal(err)
	}
	if memBackend == nil {
		t.Fatal("nil memBackend")
	}
	t.Cleanup(func() {
		if err := memBackend.Close(t.Context()); err != nil {
			t.Error(err)
		}
	})

	chatSession, restore, err := chat.NewSession(t.Context(), &client, openai.ChatModelGPT4o, input, output, memBackend)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(restore)
	if chatSession == nil {
		t.Fatal("nil chatSession")
	}

	typeInTerminal("hello")

	done, err := chatSession.RunOnce(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if done {
		t.Fatal("session ended after one prompt")
	}

	t.Log(output.String())
}

func TestChunkString(t *testing.T) {
	var (
		input     = "This is a test string that is longer than the chunk size."
		chunkSize = int64(8)
	)

	chunks, err := chat.ChunkString(input, chunkSize)
	if err != nil {
		t.Fatal(err)
	}

	expectedChunks := []string{
		"This is a test string",
		"that is longer than",
		"the chunk size.",
	}

	if !slices.Equal(chunks, expectedChunks) {
		t.Fatalf("chunks = %q, want %q", chunks, expectedChunks)
	}
}

type fakeChatTransport struct{ t *testing.T }

func (f fakeChatTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	f.t.Helper()
	if r.URL.Path != "/v1/chat/completions" {
		f.t.Fatalf("unexpected request: %s", r.URL.Path)
	}
	body := `{"id":"chatcmpl_test","object":"chat.completion","model":"test","choices":[{"index":0,"message":{"role":"assistant","content":"Hello from a fake transport"},"finish_reason":"stop"}],"usage":{"total_tokens":8}}`
	return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"application/json"}}, Body: io.NopCloser(strings.NewReader(body)), Request: r}, nil
}
