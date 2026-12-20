// Package toolcall validates direct Responses function calls and formats
// their results. It never runs a command or sends a request.
package toolcall

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"regexp"
	"strings"
)

var functionName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)
var callID = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,256}$`)

type functionCall struct {
	Type      string `json:"type"`
	ID        string `json:"id"`
	CallID    string `json:"call_id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
	Status    string `json:"status"`
	Namespace string `json:"namespace"`
	Async     bool   `json:"async"`
	Caller    *struct {
		Type string `json:"type"`
	} `json:"caller"`
}

const maxBytes = 16 << 20

// Call holds validated arguments, still untrusted application data.
type Call struct {
	ID        string
	Name      string
	Arguments jsontext.Value
}

// Parse checks a single completed, synchronous function call against a name
// supplied by the host. The host must authorize the specific arguments and
// handle duplicate invocations before performing any side effects.
func Parse(raw []byte, expected string) (Call, error) {
	if !functionName.MatchString(expected) {
		return Call{}, errors.New("invalid expected function name")
	}
	var c functionCall
	if len(raw) > maxBytes || json.Unmarshal(raw, &c, json.RejectUnknownMembers(true)) != nil ||
		c.Type != "function_call" || c.Status != "completed" || c.Name != expected || !callID.MatchString(c.CallID) ||
		c.Namespace != "" || c.Async || c.Caller != nil && c.Caller.Type != "direct" {
		return Call{}, errors.New("expected a matching, completed direct function call")
	}
	args := jsontext.Value(strings.Trim(c.Arguments, " \t\n\r"))
	if args.Kind() != '{' || !args.IsValid() {
		return Call{}, errors.New("expected one JSON object as function arguments")
	}
	return Call{ID: c.CallID, Name: c.Name, Arguments: args}, nil
}

// Output returns a Responses function_call_output JSON item with a string result.
func Output(id, result string) (jsontext.Value, error) {
	if !callID.MatchString(id) {
		return nil, errors.New("invalid function call ID")
	}
	if len(result) > maxBytes {
		return nil, errors.New("function result exceeds 16 MiB")
	}
	b, err := json.Marshal(map[string]string{"type": "function_call_output", "call_id": id, "output": result})
	if err != nil {
		return nil, errors.New("invalid function output text")
	}
	if len(b) > maxBytes {
		return nil, errors.New("function result exceeds 16 MiB")
	}
	return b, nil
}

// Decode parses a direct call into a host-defined argument type. Use a struct
// with explicit JSON tags to reject unknown fields. Check required fields,
// permissions and duplicate IDs in trusted code before doing any work.
func Decode[T any](raw []byte, expected string) (id string, args T, err error) {
	c, err := Parse(raw, expected)
	if err != nil {
		return "", args, err
	}
	if err := json.Unmarshal(c.Arguments, &args, json.RejectUnknownMembers(true)); err != nil {
		var zero T
		return "", zero, errors.New("arguments do not match the expected type")
	}
	return c.ID, args, nil
}

// ReadFile answers a completed read_file call from a single text snapshot.
// The host supplies the expected call ID, authorized label and contents.
// No paths are opened. The host remains responsible for replay protection.
func ReadFile(raw []byte, expectedID, label, text string) (jsontext.Value, error) {
	id, args, err := Decode[struct {
		Name string `json:"name"`
	}](raw, "read_file")
	if err != nil {
		return nil, err
	}
	if id != expectedID || label == "" || args.Name != label {
		return nil, errors.New("file read not authorized for this call and label")
	}
	return Output(id, text)
}
