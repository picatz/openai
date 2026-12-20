package conversation

import (
	"encoding/json/v2"
	"errors"
	"io"
	"maps"
	"slices"
	"strings"
	"unicode"
)

// Transcript transfers visible messages and optionally saved file snapshots. In particular, do
// not import raw provider items that would bypass message reconstruction.
type Transcript struct {
	Version  int               `json:"version"`
	API      API               `json:"api"`
	Endpoint string            `json:"endpoint"`
	Model    string            `json:"model"`
	Files    map[string]string `json:"files,omitempty"`
	Messages []Message         `json:"messages"`
}

func (s Session) Transcript(includeFiles bool) Transcript {
	t := Transcript{Version: 1, API: s.API, Endpoint: s.Endpoint, Model: s.Model, Messages: s.Messages}
	if includeFiles && len(s.Files) > 0 {
		t.Version = 2
		t.Files = s.Files
	}
	return t
}

// Import creates a fresh session. An archive cannot select a destination,
// overwrite an existing ID or restore another account's provider state.
func Import(r io.Reader, endpoint string, includeFiles bool) (Session, error) {
	b, err := io.ReadAll(io.LimitReader(r, maxSessionBytes+1))
	if err != nil {
		return Session{}, err
	}
	var t Transcript
	if len(b) > maxSessionBytes || json.Unmarshal(b, &t, json.RejectUnknownMembers(true)) != nil ||
		(t.Version != 1 || t.Files != nil) && (t.Version != 2 || len(t.Files) == 0) || t.API != Chat && t.API != Responses || strings.TrimSpace(t.Model) == "" || strings.IndexFunc(t.Model, unicode.IsControl) >= 0 || len(t.Model) > 1024 {
		return Session{}, errors.New("invalid transcript; expected version 1 or 2 and at most 8 MiB")
	}
	if endpoint == "" || t.Endpoint != endpoint {
		return Session{}, errors.New("transcript belongs to a different endpoint")
	}
	if _, err := completeTurns(t.Messages); err != nil {
		return Session{}, err
	}
	s := New(t.API, endpoint, t.Model)
	if t.Version == 2 && !includeFiles {
		return Session{}, errors.New("transcript contains local files, review it and use --include-files to import")
	}
	s.Files = t.Files
	if err := s.validateFiles(); err != nil {
		return Session{}, err
	}
	s.Messages = t.Messages
	return s, nil
}

// completeTurns excludes the optional leading instructions.
func completeTurns(messages []Message) ([]Message, error) {
	if len(messages) > 0 && messages[0].Role == "system" {
		messages = messages[1:]
	}
	for i := 0; i < len(messages); i += 2 {
		if i+1 >= len(messages) || messages[i].Role != "user" || messages[i+1].Role != "assistant" {
			return nil, errors.New("expected complete user and assistant turns")
		}
	}
	return messages, nil
}

// Fork keeps the instructions and the latest n exchanges. Zero means all.
// A fresh identity prevents replay state from reintroducing omitted history.
func (s Session) Fork(n int, includeFiles bool) (Session, error) {
	if n < 0 {
		return Session{}, errors.New("negative turn count")
	}
	turns, err := completeTurns(s.Messages)
	if err != nil {
		return Session{}, err
	}
	fork := New(s.API, s.Endpoint, s.Model)
	fork.Messages = slices.Clone(s.Messages[:len(s.Messages)-len(turns)])
	if n > 0 && n < len(turns)/2 {
		turns = turns[len(turns)-2*n:]
	}
	fork.Messages = append(fork.Messages, turns...)
	if includeFiles {
		fork.Files = maps.Clone(s.Files)
	}
	return fork, nil
}
