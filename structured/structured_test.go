package structured_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"
	"github.com/picatz/openai/hosted"
	"github.com/picatz/openai/structured"
)

func ExampleDecode() {
	client := openai.NewClient()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	r, err := hosted.Wait(ctx, &client.Responses, "resp_example")
	if err != nil {
		fmt.Println(err)
		return
	}
	type Summary struct {
		Summary string `json:"summary"`
	}
	result, err := structured.Decode[Summary](r)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(result.Summary)
}

func TestDecode(t *testing.T) {
	type result struct {
		ID int64 `json:"id"`
	}
	const good = `{"type":"output_text","text":"{\"id\":9007199254740993}"}`
	for _, tc := range []struct {
		name, parts string
		want        result
		wantErr     bool
		sentinel    error
	}{
		{"completed", good, result{9007199254740993}, false, nil},
		{"refused", `{"type":"refusal","refusal":"private"}`, result{}, true, structured.ErrRefused},
		{"unknown member", `{"type":"output_text","text":"{\"id\":1,\"private\":2}"}`, result{}, true, nil},
		{"duplicate member", `{"type":"output_text","text":"{\"id\":1,\"id\":2}"}`, result{}, true, nil},
		{"multiple", good + "," + good, result{}, true, nil},
		{"empty", "", result{}, true, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var r responses.Response
			if err := json.Unmarshal([]byte(`{"status":"completed","output":[{"type":"reasoning"},{"type":"message","content":[`+tc.parts+`]}]}`), &r); err != nil {
				t.Fatal(err)
			}
			got, err := structured.Decode[result](&r)
			if got != tc.want || (err != nil) != tc.wantErr {
				t.Fatalf("Decode = (%v, %v), want %v, wantErr=%v", got, err, tc.want, tc.wantErr)
			}
			if tc.sentinel != nil && !errors.Is(err, tc.sentinel) {
				t.Fatal(got, err)
			}
			if err != nil && strings.Contains(err.Error(), "private") {
				t.Fatal(err)
			}
		})
	}
	for _, r := range []*responses.Response{nil, {Status: "cancelled"}, {Status: "incomplete"}, {Status: "in_progress"}, {Status: "failed"}} {
		if _, err := structured.Decode[result](r); !errors.Is(err, structured.ErrNotCompleted) {
			t.Fatal(err)
		}
	}
}
