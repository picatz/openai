// Package chatgpt manages this CLI's own Sign in with ChatGPT registrations.
package chatgpt

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"time"

	"github.com/gofrs/flock"
	"github.com/picatz/openai/internal/safefile"
)

type account struct {
	ClientID     string
	Subject      string
	IDToken      string
	AccessToken  string
	RefreshToken string
	Expiry       time.Time
	Scopes       []string
}

type registry struct {
	Host     string
	Accounts map[string]account
}

type Status struct {
	Name       string `json:"name"`
	SignedIn   bool   `json:"signed_in"`
	PlanAccess bool   `json:"plan_access"`
}

var validName = regexp.MustCompile(`^[a-z][a-z0-9_-]{0,62}$`)

func Directory() (string, error) {
	dir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(dir, "picatz-openai", "chatgpt"), nil
}

func read(dir string) (registry, error) {
	var r registry
	info, err := os.Lstat(dir)
	if errors.Is(err, os.ErrNotExist) {
		return r, nil
	}
	if err != nil {
		return r, err
	}
	if !info.IsDir() || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
		return r, errors.New("ChatGPT credentials require a private directory (0700)")
	}
	f, err := safefile.OpenRegular(filepath.Join(dir, "accounts.json"))
	if errors.Is(err, os.ErrNotExist) {
		return r, nil
	}
	if err != nil {
		return r, err
	}
	defer f.Close()
	info, err = f.Stat()
	if err != nil {
		return r, err
	}
	if runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
		return r, errors.New("ChatGPT credentials require a private file (0600)")
	}
	b, err := io.ReadAll(io.LimitReader(f, 4<<20+1))
	if err != nil || len(b) > 4<<20 || json.Unmarshal(b, &r) != nil || r.Host == "" || r.Accounts == nil {
		return registry{}, errors.New("invalid ChatGPT credentials file")
	}
	return r, nil
}

func save(dir string, r registry) error {
	b, err := json.Marshal(r)
	if err != nil || len(b) > 4<<20 {
		return errors.New("cannot encode ChatGPT credentials")
	}
	f, err := os.CreateTemp(dir, ".pending-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	if _, err = f.Write(b); err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), filepath.Join(dir, "accounts.json"))
}

// Serialize rotating refresh tokens across CLI processes. The OS releases
// the lock on exit, including interrupted logins.
func update(ctx context.Context, dir, name string, fn func(*registry) error) error {
	if !validName.MatchString(name) {
		return errors.New("use a short lowercase account name starting with a letter (letters, numbers, _ and -)")
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	info, err := os.Lstat(dir)
	if err != nil || !info.IsDir() {
		return errors.New("invalid ChatGPT credential directory")
	}
	lock := flock.New(filepath.Join(dir, "accounts.lock"))
	ok, err := lock.TryLockContext(ctx, 50*time.Millisecond)
	if err != nil {
		return err
	}
	if !ok {
		return errors.New("ChatGPT credentials are busy")
	}
	defer lock.Unlock()
	r, err := read(dir)
	if err != nil {
		return err
	}
	if r.Host == "" {
		id := [16]byte{}
		rand.Read(id[:])
		id[6] = id[6]&15 | 64
		id[8] = id[8]&63 | 128
		r = registry{Host: fmt.Sprintf("urn:uuid:%x-%x-%x-%x-%x", id[:4], id[4:6], id[6:8], id[8:10], id[10:]), Accounts: map[string]account{}}
		if err := save(dir, r); err != nil {
			return err
		}
	}
	return fn(&r)
}

func List(dir string) ([]Status, error) {
	r, err := read(dir)
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(r.Accounts))
	for name := range r.Accounts {
		names = append(names, name)
	}
	slices.Sort(names)
	statuses := make([]Status, 0, len(names))
	for _, name := range names {
		a := r.Accounts[name]
		signed := a.RefreshToken != "" || a.AccessToken != "" && time.Now().Before(a.Expiry)
		statuses = append(statuses, Status{name, signed, signed && a.allowed()})
	}
	return statuses, nil
}

func (a account) allowed() bool {
	return slices.Contains(a.Scopes, "chatgpt.tokens.use.direct") && slices.Contains(a.Scopes, "resource.invoke")
}
