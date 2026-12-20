package conversation

import (
	"encoding/json"
	"testing"
)

func TestTurnIsolation(t *testing.T) {
	s := New(Responses, "https://example.invalid/v1/", "test")
	s.Messages = []Message{{Role: "system", Content: "brief"}}
	s.Usage = Usage{Input: 3, Output: 2, Total: 5}
	s.ResponsesItems = []json.RawMessage{json.RawMessage(`{"id":1}`)}
	req := s.Request("question", true)
	if !req.WebSearch || req.Messages[1].Content != "question" || req.Model != s.Model {
		t.Fatal(req)
	}
	req.Messages[0].Content = "other"
	req.ResponsesItems[0][0] = '!'
	if len(s.Messages) != 1 || s.Messages[0].Content != "brief" || !json.Valid(s.ResponsesItems[0]) {
		t.Fatal("backend changed history")
	}
	r := Result{Text: "answer", ResponseID: "resp_x", Usage: Usage{Input: 7, Output: 1, Total: 8}, ResponsesItems: []json.RawMessage{json.RawMessage(`{"id":2}`)}}
	s.AppendTurn("question", r)
	r.ResponsesItems[0][0] = '!'
	if s.Usage != (Usage{Input: 10, Output: 3, Total: 13}) || s.LastResponseID != "resp_x" || len(s.Messages) != 3 || s.Messages[2].Content != "answer" || !json.Valid(s.ResponsesItems[0]) {
		t.Fatal(s)
	}
}
