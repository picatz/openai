package conversation

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"time"
	"uuid"

	"github.com/picatz/openai/internal/safefile"
)

const maxSessionBytes = 8 << 20

// Transcripts created before UUIDv7 use 27-character KSUIDs.
var legacyID = regexp.MustCompile(`^[0-9A-Za-z]{27}$`)
var ErrConflict = errors.New("session changed in another process; reload it before saving")

var validName = regexp.MustCompile(`^[a-z][a-z0-9_-]{0,62}$`)

type Store struct {
	Dir   string
	named bool
}

// NamedStore keeps human-readable IDs separate from generated session IDs.
func NamedStore(dir string) *Store { return &Store{Dir: dir, named: true} }

func (s Store) path(id string) (string, error) {
	if s.named {
		if !validName.MatchString(id) || !filepath.IsLocal(id+".json") {
			return "", fmt.Errorf("invalid name %q: use up to 63 lowercase letters, digits, hyphens or underscores starting with a letter", id)
		}
	} else if !legacyID.MatchString(id) {
		u, err := uuid.Parse(id)
		if err != nil || u.String() != id || u[6]>>4 != 7 {
			return "", fmt.Errorf("invalid session ID")
		}
	}
	return filepath.Join(s.Dir, id+".json"), nil
}
func (s Store) Load(id string) (Session, error) {
	var session Session
	path, err := s.path(id)
	if err != nil {
		return session, err
	}
	dirInfo, err := os.Lstat(s.Dir)
	if err != nil {
		return session, err
	}
	if !dirInfo.IsDir() {
		return session, fmt.Errorf("history directory must not be a symlink or file")
	}
	f, err := safefile.OpenRegular(path)
	if err != nil {
		return session, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxSessionBytes+1))
	if err != nil {
		return session, err
	}
	return decodeSession(id, data)
}

func decodeSession(id string, data []byte) (Session, error) {
	var session Session
	if len(data) > maxSessionBytes {
		return session, fmt.Errorf("session exceeds 8 MiB")
	}
	if err := json.Unmarshal(data, &session); err != nil {
		return session, fmt.Errorf("decode session %s: %w", id, err)
	}
	if session.Version != session.storageVersion() || session.ID != id || session.Revision < 1 || (session.API != Chat && session.API != Responses) || session.Model == "" {
		return Session{}, fmt.Errorf("invalid or unsupported session %s", id)
	}
	if err := session.validateFiles(); err != nil {
		return Session{}, err
	}
	for _, m := range session.Messages {
		if m.Role != "system" && m.Role != "user" && m.Role != "assistant" {
			return Session{}, fmt.Errorf("unsupported message role %q", m.Role)
		}
	}
	return session, nil
}

// PartialListError accompanies the readable subset of a history listing.
type PartialListError int

func (e PartialListError) Error() string {
	return fmt.Sprintf("incomplete history listing (%d unreadable records)", e)
}

func (s Store) List() ([]Session, error) {
	info, err := os.Lstat(s.Dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.IsDir() {
		return nil, fmt.Errorf("history directory must not be a symlink or file")
	}
	entries, err := os.ReadDir(s.Dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var skipped PartialListError
	var sessions []Session
	for _, entry := range entries {
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".json" {
			continue
		}
		id := entry.Name()[:len(entry.Name())-5]
		session, err := s.Load(id)
		if err != nil {
			skipped++
			continue
		}
		sessions = append(sessions, session)
	}
	sort.Slice(sessions, func(i, j int) bool { return sessions[i].Updated.After(sessions[j].Updated) })
	if skipped > 0 {
		return sessions, skipped
	}
	return sessions, nil
}

// Save is atomic and checks the loaded revision under an exclusive lock. An
// interrupted write leaves the previous history intact; a concurrent writer is
// rejected instead of silently replacing newer history.
func (s Store) Save(session *Session) error {
	path, err := s.path(session.ID)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(s.Dir, 0700); err != nil {
		return err
	}
	info, err := os.Lstat(s.Dir)
	if err != nil {
		return err
	}
	if !info.IsDir() {
		return fmt.Errorf("history directory must not be a symlink or file")
	}
	unlock, err := lockSession(path)
	if err != nil {
		return err
	}
	defer unlock()
	current, err := s.Load(session.ID)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err == nil && (current.Revision != session.Revision || !current.Created.Equal(session.Created)) || errors.Is(err, os.ErrNotExist) && session.Revision != 0 {
		return ErrConflict
	}
	next, data, err := encodeNext(session)
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(s.Dir, ".session-*")
	if err != nil {
		return err
	}
	name := f.Name()
	defer os.Remove(name)
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(name, path); err != nil {
		return err
	}
	*session = next
	return nil
}

func encodeNext(session *Session) (Session, []byte, error) {
	if err := session.validateFiles(); err != nil {
		return Session{}, nil, err
	}
	next := session.Clone()
	next.Version = next.storageVersion()
	next.Revision++
	next.Updated = time.Now().UTC()
	data, err := json.MarshalIndent(next, "", "  ")
	if err != nil {
		return Session{}, nil, err
	}
	if len(data) > maxSessionBytes {
		return Session{}, nil, fmt.Errorf("session exceeds 8 MiB")
	}
	return next, data, nil
}

func lockSession(path string) (func(), error) {
	lock, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		if errors.Is(err, os.ErrExist) {
			return nil, fmt.Errorf("session is locked by another writer; if no CLI is running, remove %s.lock", filepath.Base(path))
		}
		return nil, err
	}
	return func() { lock.Close(); os.Remove(path + ".lock") }, nil
}

// Delete only removes the exact record inspected by the caller.
func (s Store) Delete(expected Session) error {
	path, err := s.path(expected.ID)
	if err != nil {
		return err
	}
	dir, err := os.Lstat(s.Dir)
	if err != nil {
		return err
	}
	if !dir.IsDir() {
		return errors.New("invalid history directory")
	}
	unlock, err := lockSession(path)
	if err != nil {
		return err
	}
	defer unlock()
	current, err := s.Load(expected.ID)
	if err != nil {
		return err
	}
	if current.Revision != expected.Revision || !current.Created.Equal(expected.Created) {
		return ErrConflict
	}
	return os.Remove(path)
}
