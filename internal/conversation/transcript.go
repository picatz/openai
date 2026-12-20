package conversation

import (
	"encoding/json/v2"
	"errors"
	"io"
	"strings"
	"unicode"
)

// Transcript transfers visible text and instructions only. In particular, do
// not import raw provider items that would bypass message reconstruction.
type Transcript struct {
	Version  int       `json:"version"`
	API      API       `json:"api"`
	Endpoint string    `json:"endpoint"`
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
}

func (s Session) Transcript() Transcript {
	return Transcript{1, s.API, s.Endpoint, s.Model, s.Messages}
}

// Import creates a fresh session. An archive cannot select a destination,
// overwrite an existing ID or restore another account's provider state.
func Import(r io.Reader, endpoint string) (Session, error) {
	b, err := io.ReadAll(io.LimitReader(r, maxSessionBytes+1))
	if err != nil {
		return Session{}, err
	}
	var t Transcript
	if len(b) > maxSessionBytes || json.Unmarshal(b, &t, json.RejectUnknownMembers(true)) != nil ||
		t.Version != 1 || t.API != Chat && t.API != Responses || strings.TrimSpace(t.Model) == "" || strings.IndexFunc(t.Model, unicode.IsControl) >= 0 || len(t.Model) > 1024 {
		return Session{}, errors.New("invalid transcript; expected version 1 and at most 8 MiB")
	}
	if endpoint == "" || t.Endpoint != endpoint {
		return Session{}, errors.New("transcript belongs to a different endpoint")
	}
	messages := t.Messages
	if len(messages) > 0 && messages[0].Role == "system" {
		messages = messages[1:]
	}
	for len(messages) > 0 {
		if len(messages) < 2 || messages[0].Role != "user" || messages[1].Role != "assistant" {
			return Session{}, errors.New("expected complete user and assistant turns")
		}
		messages = messages[2:]
	}
	s := New(t.API, endpoint, t.Model)
	s.Messages = t.Messages
	return s, nil
}
