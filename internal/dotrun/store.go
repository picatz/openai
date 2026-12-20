// Package dotrun persists a private FIFO and the results of background Dot runs.
// The short queue lock serializes transitions. A separate OS lock identifies
// the one worker allowed to dispatch requests. Network calls hold no queue lock.
package dotrun

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/picatz/openai/internal/conversation"
	"github.com/picatz/openai/internal/filelock"
	"github.com/picatz/openai/internal/safefile"
	"github.com/picatz/openai/internal/taskrun"
)

type Job struct {
	DotCreated time.Time        `json:"dot_created,omitzero"`
	QueuedAt   time.Time        `json:"-"`
	Revision   int              `json:"if_revision,omitempty"` // Zero permits the latest saved conversation.
	Dot        string           `json:"dot"`
	Model      string           `json:"model"`
	API        conversation.API `json:"api"`
	Timeout    time.Duration    `json:"timeout_ns"`
	WebSearch  bool             `json:"web_search,omitempty"`
}

type Run struct {
	Job
	ID        string         `json:"id"`
	Status    taskrun.Status `json:"status"`
	Created   time.Time      `json:"created"`
	Started   *time.Time     `json:"started,omitempty"`
	Finished  *time.Time     `json:"finished,omitempty"`
	Steps     int            `json:"steps"`
	Completed int            `json:"completed"`
	Error     string         `json:"error,omitempty"`
}

type Queue struct{ dir string }

var validID = regexp.MustCompile(`^[0-9a-f]{16}-[a-z2-7]{26}$`)

func Open(history, scope string) (*Queue, error) {
	if history == "" || scope == "" {
		return nil, errors.New("background work requires a history directory and scope")
	}
	root := filepath.Join(history, "dot-runs")
	dir := filepath.Join(root, fmt.Sprintf("%x", sha256.Sum256([]byte(scope))))
	for _, path := range []string{root, dir, filepath.Join(dir, "pending"), filepath.Join(dir, "history")} {
		if err := os.MkdirAll(path, 0700); err != nil {
			return nil, err
		}
		info, err := os.Lstat(path)
		if err != nil {
			return nil, err
		}
		if !info.IsDir() || runtime.GOOS != "windows" && info.Mode().Perm()&0077 != 0 {
			return nil, fmt.Errorf("expected private run directory: %s", path)
		}
	}
	return &Queue{dir: dir}, nil
}

func (q *Queue) locked(ctx context.Context, fn func() error) error {
	lock, err := filelock.Acquire(ctx, filepath.Join(q.dir, "queue.lock"))
	if err != nil {
		return err
	}
	defer lock.Close()
	return fn()
}

func write(path string, v any) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".pending-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	err = json.NewEncoder(f).Encode(v)
	if err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func read(path string, v any, limit int64) error {
	f, err := safefile.OpenRegular(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if info.Size() > limit {
		return errors.New("run file too large")
	}
	return json.NewDecoder(io.LimitReader(f, limit)).Decode(v)
}

func (q *Queue) path(dir, id string) string { return filepath.Join(q.dir, dir, id+".json") }

func (q *Queue) load(id string) (Run, error) {
	var r Run
	if !validID.MatchString(id) {
		return r, errors.New("invalid run ID")
	}
	err := read(q.path("pending", id), &r, 64<<10)
	if errors.Is(err, os.ErrNotExist) {
		err = read(q.path("history", id), &r, 64<<10)
	}
	if errors.Is(err, os.ErrNotExist) {
		return r, fmt.Errorf("unknown run %s in this endpoint and account", id)
	}
	if err != nil {
		return r, err
	}
	if r.ID != id {
		return Run{}, errors.New("run ID mismatch")
	}
	if r.Status == taskrun.Running {
		active, err := q.alive()
		if err != nil {
			return Run{}, err
		}
		if !active {
			if err := q.interrupt(&r); err != nil {
				return Run{}, err
			}
		}
	}
	return r, nil
}

func (q *Queue) save(r Run) error {
	path := q.path("pending", r.ID)
	if err := write(path, r); err != nil {
		return err
	}
	if r.Finished != nil {
		return os.Rename(path, q.path("history", r.ID))
	}
	return nil
}

// Payloads live outside the index. Listing and polling never read prompts or replies.
func (q *Queue) Enqueue(ctx context.Context, j Job, prompts []string) (Run, error) {
	var r Run
	if err := j.Validate(prompts); err != nil {
		return r, err
	}
	err := q.locked(ctx, func() error {
		now := time.Now().UTC()
		id := fmt.Sprintf("%016x-%s", now.UnixNano(), strings.ToLower(rand.Text()[:26]))
		r = Run{Job: j, ID: id, Status: taskrun.Queued, Created: now, Steps: len(prompts)}
		input := filepath.Join(q.dir, id+".input")
		if err := write(input, prompts); err != nil {
			return err
		}
		if err := q.save(r); err != nil {
			os.Remove(input)
			return err
		}
		return nil
	})
	return r, err
}

// Validate applies the same input limits during preview, submission and dispatch.
func (j Job) Validate(prompts []string) error {
	if j.Revision < 0 {
		return errors.New("invalid Dot revision")
	}
	if j.WebSearch && j.API != conversation.Responses {
		return errors.New("web search requires the Responses API")
	}
	if j.Dot == "" || j.Model == "" || len(j.Model) > 1024 || len(j.Dot) > 63 || j.API != conversation.Chat && j.API != conversation.Responses {
		return errors.New("invalid Dot configuration")
	}
	if j.Timeout <= 0 || j.Timeout > 24*time.Hour {
		return errors.New("run timeout must be positive and at most 24h")
	}
	if len(prompts) < 1 || len(prompts) > 8 {
		return errors.New("a run requires 1 to 8 prompts")
	}
	size := 0
	for _, p := range prompts {
		if strings.TrimSpace(p) == "" {
			return errors.New("empty step prompt")
		}
		size += len(p)
	}
	if size > 1<<20 {
		return errors.New("combined run prompts exceed 1 MiB")
	}
	return nil
}

func (q *Queue) Get(ctx context.Context, id string) (r Run, err error) {
	err = q.locked(ctx, func() error { r, err = q.load(id); return err })
	return
}

func (q *Queue) List(ctx context.Context, dot string, limit int) ([]Run, error) {
	rows := []Run{}
	err := q.locked(ctx, func() error {
		var ids []string
		for _, folder := range []string{"pending", "history"} {
			entries, err := os.ReadDir(filepath.Join(q.dir, folder))
			if err != nil {
				return err
			}
			for _, e := range entries {
				if id, ok := strings.CutSuffix(e.Name(), ".json"); ok && validID.MatchString(id) {
					ids = append(ids, id)
				}
			}
		}
		slices.Sort(ids)
		for _, id := range slices.Backward(ids) {
			r, err := q.load(id)
			if err != nil {
				return err
			}
			if dot == "" || r.Dot == dot {
				rows = append(rows, r)
			}
			if len(rows) == limit {
				break
			}
		}
		return nil
	})
	return rows, err
}

func (q *Queue) Cancel(ctx context.Context, id string) error {
	return q.locked(ctx, func() error {
		r, err := q.load(id)
		if err != nil {
			return err
		}
		if r.Status == taskrun.Cancelled {
			return nil
		}
		if r.Finished != nil {
			return fmt.Errorf("run already %s", r.Status)
		}
		return q.finish(r, taskrun.Cancelled, "")
	})
}

func (q *Queue) finish(r Run, status taskrun.Status, reason string) error {
	now := time.Now().UTC()
	r.Finished = &now
	r.Status = status
	r.Error = reason
	return q.save(r)
}
