package toolcall_test

import (
	"encoding/json"
	"fmt"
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

func ExampleDecode() {
	type args struct {
		City string `json:"city"`
	}
	raw := []byte(`{"type":"function_call","name":"time_zone","arguments":"{\"city\":\"Tokyo\"}","status":"completed","call_id":"call_1"}`)
	id, a, err := toolcall.Decode[args](raw, "time_zone")
	if err != nil {
		return
	}
	// The host chooses the permitted cities and controls the result.
	zones := map[string]string{"Tokyo": "Asia/Tokyo"}
	zone, ok := zones[a.City]
	if !ok {
		return
	}
	item, err := toolcall.Output(id, zone)
	if err != nil {
		return
	}
	var result map[string]string
	if err := json.Unmarshal(item, &result); err != nil {
		return
	}
	fmt.Println(result["call_id"], result["output"])
	// Output: call_1 Asia/Tokyo
}

func TestDecode(t *testing.T) {
	type args struct {
		ID int `json:"id"`
	}
	for _, arg := range []string{`{"id":1,"extra":true}`, `{"ID":1}`, `{"id":"1"}`, `{"id":1,"id":2}`} {
		raw, err := json.Marshal(map[string]string{"status": "completed", "type": "function_call", "name": "lookup", "arguments": arg, "call_id": "call_1"})
		if err != nil {
			t.Fatal(err)
		}
		if id, a, err := toolcall.Decode[args](raw, "lookup"); err == nil || id != "" || a.ID != 0 {
			t.Fatal(id, a, err)
		}
	}
}
