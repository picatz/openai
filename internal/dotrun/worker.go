package dotrun

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/picatz/openai/internal/filelock"
	"github.com/picatz/openai/internal/taskrun"
)

var ErrRunning = errors.New("daemon already running")

type Worker struct {
	q     *Queue
	lease *os.File
}

func (q *Queue) leasePath() string { return filepath.Join(q.dir, "daemon.lock") }
func (q *Queue) stopPath() string  { return filepath.Join(q.dir, "stop") }

// Call under queue.lock so checking ownership and changing state cannot
// race a new worker. No process ID is stored or signalled.
func (q *Queue) alive() (bool, error) {
	f, err := filelock.Try(q.leasePath())
	if errors.Is(err, filelock.ErrBusy) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	return false, f.Close()
}

func (q *Queue) Active(ctx context.Context) (active bool, err error) {
	err = q.locked(ctx, func() error { active, err = q.alive(); return err })
	return
}

func (q *Queue) Stop(ctx context.Context) error {
	return q.locked(ctx, func() error {
		active, err := q.alive()
		if err != nil || !active {
			return err
		}
		return write(q.stopPath(), true)
	})
}

func (q *Queue) Start(ctx context.Context) (*Worker, error) {
	var w Worker
	err := q.locked(ctx, func() error {
		lease, err := filelock.Try(q.leasePath())
		if errors.Is(err, filelock.ErrBusy) {
			return ErrRunning
		}
		if err != nil {
			return err
		}
		if err := os.Remove(q.stopPath()); err != nil && !errors.Is(err, os.ErrNotExist) {
			lease.Close()
			return err
		}
		w = Worker{q: q, lease: lease}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &w, nil
}

func (w *Worker) Close() {
	if w.lease != nil {
		w.lease.Close()
		w.lease = nil
	}
}

func (w *Worker) stopping() (bool, error) {
	_, err := os.Lstat(w.q.stopPath())
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil, err
}

// Next must be called serially after completing the previous run. If a
// worker died after dispatch we cannot know whether the provider billed it.
// Mark it interrupted and never replay it automatically.
func (w *Worker) Next(ctx context.Context, exitIfIdle bool) (run Run, prompts []string, err error) {
	q := w.q
	err = q.locked(ctx, func() error {
		if w.lease == nil {
			return os.ErrClosed
		}
		stop, err := w.stopping()
		if err != nil {
			return err
		}
		if stop {
			w.Close()
			return nil
		}
		entries, err := os.ReadDir(filepath.Join(q.dir, "pending"))
		if err != nil {
			return err
		}
		for _, e := range entries {
			id, ok := strings.CutSuffix(e.Name(), ".json")
			if !ok || !validID.MatchString(id) {
				continue
			}
			r, err := q.load(id)
			if err != nil {
				return err
			}
			if r.Finished != nil {
				if err := os.Rename(q.path("pending", id), q.path("history", id)); err != nil {
					return err
				}
				continue
			}
			if r.Status != taskrun.Queued {
				if err := q.interrupt(&r); err != nil {
					return err
				}
				continue
			}
			var steps []string
			if read(filepath.Join(q.dir, id+".input"), &steps, 8<<20) != nil || len(steps) != r.Steps || validate(r.Job, steps) != nil {
				if err := q.finish(r, taskrun.Failed, "invalid run input"); err != nil {
					return err
				}
				continue
			}
			now := time.Now().UTC()
			r.Status = taskrun.Running
			r.Started = &now
			run, prompts = r, steps
			return q.save(r)
		}
		// Release under the same lock as Enqueue, so a submitter never sees
		// an exiting worker after publishing work it hasn't seen.
		if exitIfIdle {
			w.Close()
		}
		return nil
	})
	return
}

func (q *Queue) interrupt(r *Run) error {
	r.Status = taskrun.Interrupted
	r.Error = "worker exited; check history before resubmitting"
	now := time.Now().UTC()
	r.Finished = &now
	return q.save(*r)
}

func (q *Queue) replyPath(id string, step int) string {
	return filepath.Join(q.dir, fmt.Sprintf("%s.%d.reply", id, step))
}

func (q *Queue) Reply(r Run, step int) (string, error) {
	if !validID.MatchString(r.ID) || step < 1 || step > r.Completed {
		return "", errors.New("no completed reply at this step")
	}
	var text string
	err := read(q.replyPath(r.ID, step), &text, 64<<20)
	return text, err
}
