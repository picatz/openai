package toolcall

import (
	"bufio"
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"io"
	"strconv"
	"unicode/utf8"
)

// ServeSnapshot offers one immutable read_file tool over MCP stdio
// (2025-11-25). The peer can read the granted text repeatedly until EOF.
// The caller owns the streams and should close them to interrupt blocked I/O.
func ServeSnapshot(ctx context.Context, in io.Reader, out io.Writer, label, text string) error {
	if label == "" || len(label) > 128 || len(text) > 1<<20 || !utf8.ValidString(label) || !utf8.ValidString(text) {
		return errors.New("expected a short UTF-8 label and up to 1 MiB of UTF-8 text")
	}
	peer := snapshot{label: label, text: text}
	scanner := bufio.NewScanner(in)
	scanner.Buffer(nil, 1<<20)
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		reply := peer.handle(scanner.Bytes())
		if reply == nil {
			continue
		}
		b, err := json.Marshal(reply)
		if err != nil {
			return err
		}
		if _, err := out.Write(append(b, '\n')); err != nil {
			return err
		}
	}
	return scanner.Err()
}

type snapshot struct {
	label, text        string
	initialized, ready bool
}
type object = map[string]any

func (s *snapshot) handle(raw []byte) object {
	var req struct {
		Version string         `json:"jsonrpc"`
		Method  string         `json:"method"`
		ID      jsontext.Value `json:"id"`
		Params  jsontext.Value `json:"params"`
	}
	var id jsontext.Value
	fail := func(code int, message string) object {
		r := object{"jsonrpc": "2.0", "error": object{"code": code, "message": message}, "id": nil}
		if len(id) > 0 {
			r["id"] = id
		}
		return r
	}
	if !jsontext.Value(raw).IsValid() {
		return fail(-32700, "Parse error")
	}
	if json.Unmarshal(raw, &req) != nil || req.Version != "2.0" || req.Method == "" {
		return fail(-32600, "Invalid Request")
	}
	if req.ID == nil {
		if req.Method == "notifications/initialized" && s.initialized {
			s.ready = true
		}
		return nil
	}
	if req.ID.Kind() != '"' {
		if _, err := strconv.ParseInt(string(req.ID), 10, 64); err != nil {
			return fail(-32600, "Invalid Request")
		}
	}
	id = req.ID
	var result object
	switch {
	case req.Method == "ping":
		result = object{}
	case req.Method == "initialize" && !s.initialized:
		var init struct {
			Version string `json:"protocolVersion"`
		}
		if json.Unmarshal(req.Params, &init) != nil || init.Version == "" {
			return fail(-32602, "Invalid params")
		}
		s.initialized = true
		result = object{"protocolVersion": "2025-11-25", "serverInfo": object{"name": "picatz-openai-snapshot", "version": "1"}, "capabilities": object{"tools": object{}}}
	case !s.ready:
		return fail(-32600, "Initialization required")
	case req.Method == "tools/list":
		schema := object{"type": "object", "properties": object{"name": object{"type": "string", "enum": []string{s.label}}}, "required": []string{"name"}, "additionalProperties": false}
		result = object{"tools": []object{{"name": "read_file", "description": "Read the authorized text snapshot", "inputSchema": schema, "annotations": object{"readOnlyHint": true}}}}
	case req.Method == "tools/call":
		var params struct {
			Name      string `json:"name"`
			Arguments struct {
				Name string `json:"name"`
			} `json:"arguments"`
			Meta jsontext.Value `json:"_meta"`
		}
		if json.Unmarshal(req.Params, &params, json.RejectUnknownMembers(true)) != nil || params.Name != "read_file" || params.Arguments.Name != s.label {
			return fail(-32602, "Invalid tool or arguments")
		}
		result = object{"content": []object{{"type": "text", "text": s.text}}}
	default:
		return fail(-32601, "Method not found")
	}
	return object{"jsonrpc": "2.0", "id": id, "result": result}
}
