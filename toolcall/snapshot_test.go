package toolcall

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestSnapshot(t *testing.T) {
	const call = `{"jsonrpc":"2.0","id":"req","method":"tools/call","params":{"name":"read_file","arguments":{"name":"a.txt"}}}`
	lines := []string{call, `{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-11-25"}}`, `{"jsonrpc":"2.0","method":"notifications/initialized"}`, `{"jsonrpc":"2.0","id":1,"method":"tools/list"}`, strings.Replace(call, "a.txt", "../b", 1), strings.Replace(call, "read_file", "exec", 1), strings.Replace(call, `"a.txt"`, `"a.txt","extra":1`, 1), strings.Replace(call, `"a.txt"`, `"b","name":"a.txt"`, 1), call}
	var out bytes.Buffer
	if err := ServeSnapshot(t.Context(), strings.NewReader(strings.Join(lines, "\n")), &out, "a.txt", "private\ntext"); err != nil {
		t.Fatal(err)
	}
	rows := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(rows) != len(lines)-1 || strings.Count(out.String(), "private") != 1 || !strings.Contains(rows[2], "read_file") {
		t.Fatal(out.String())
	}
	for i, line := range rows {
		var r struct {
			Error  json.RawMessage
			Result json.RawMessage
		}
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		if (len(r.Error) > 0) != (i == 0 || i >= 3 && i < 7) {
			t.Fatal(line)
		}
	}
}
