package toolcall_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/picatz/openai/toolcall"
)

func TestDirect(t *testing.T) {
	const raw = `{"type":"function_call","name":"lookup","arguments":"{\"id\":42}","status":"completed","call_id":"call_a","caller":{"type":"direct"}}`
	for _, change := range [][2]string{{"direct", "program"}, {"completed", "incomplete"}, {"lookup", "other"}, {"call_a", ""}, {"function_call", "message"}, {`"name":`, `"name":"lookup","name":`}, {`"caller":`, `"async":true,"caller":`}, {`"caller":`, `"namespace":"foo","caller":`}, {`{\"id\":42}`, `[]`}, {`{\"id\":42}`, `{\"id\":42,\"id\":1}`}} {
		if _, err := toolcall.Parse([]byte(strings.Replace(raw, change[0], change[1], 1)), "lookup"); err == nil {
			t.Fatal(change)
		}
	}
	call, err := toolcall.Parse([]byte(raw), "lookup")
	if err != nil || string(call.Arguments) != `{"id":42}` || call.ID != "call_a" {
		t.Fatal(call, err)
	}
	value, err := toolcall.Output(call.ID, "answer\n")
	var result map[string]string
	if err != nil || json.Unmarshal(value, &result) != nil || result["output"] != "answer\n" || result["call_id"] != call.ID || result["type"] != "function_call_output" {
		t.Fatal(string(value), err)
	}
	if _, err := toolcall.Output("bad\nid", ""); err == nil {
		t.Fatal("invalid call ID")
	}
}
