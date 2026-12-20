package dotrun

import (
	"context"
	"errors"
	"time"

	"github.com/picatz/openai/internal/taskrun"
)

// Step generates a reply without modifying Dot history. Commit runs only
// after the reply is durable and cancellation has been checked under lock.
// Failure must be a public diagnostic, never a raw provider error.
type Step func(context.Context, Job, string) Outcome

type Outcome struct {
	Reply   string
	Commit  func() error
	Failure string
}

func (w *Worker) Serve(ctx context.Context, drain bool, step Step) error {
	defer w.Close()
	for {
		r, prompts, err := w.Next(ctx, drain)
		if err != nil || w.lease == nil {
			return err
		}
		if r.ID == "" {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(500 * time.Millisecond):
				continue
			}
		}
		if err := w.execute(ctx, r, prompts, step); err != nil {
			return err
		}
	}
}

func (w *Worker) execute(parent context.Context, r Run, prompts []string, step Step) error {
	ctx, cancel := context.WithTimeout(parent, r.Timeout)
	defer cancel()
	// Cancel the HTTP stream while the foreground worker waits for a reply.
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(250 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				stop, err := w.stopping()
				if err != nil || stop {
					cancel()
					return
				}
				current, err := w.q.Get(ctx, r.ID)
				if err != nil || current.Finished != nil {
					cancel()
					return
				}
			}
		}
	}()
	defer func() { cancel(); <-done }()
	for _, prompt := range prompts {
		var outcome Outcome
		if ctx.Err() == nil {
			current, err := w.q.Get(parent, r.ID)
			if err != nil || current.Finished != nil {
				return err
			}
			stop, err := w.stopping()
			if err != nil {
				return err
			}
			if !stop && ctx.Err() == nil {
				// Each completed step commits exactly one new history revision.
				job := r.Job
				job.QueuedAt = r.Created
				if job.Revision != 0 {
					job.Revision += current.Completed
				}
				outcome = step(ctx, job, prompt)
			}
		}
		more := false
		err := w.q.locked(context.WithoutCancel(parent), func() error {
			q := w.q
			current, err := q.load(r.ID)
			if err != nil || current.Finished != nil {
				return err
			}
			stop, err := w.stopping()
			if err != nil {
				return err
			}
			switch {
			case errors.Is(ctx.Err(), context.DeadlineExceeded):
				return q.finish(current, taskrun.Failed, "run deadline exceeded")
			case ctx.Err() != nil || stop:
				return q.interrupt(&current)
			case outcome.Failure != "":
				return q.finish(current, taskrun.Failed, outcome.Failure)
			case outcome.Commit == nil || outcome.Reply == "":
				return q.finish(current, taskrun.Failed, "missing reply")
			}
			current.Completed++
			if err := write(q.replyPath(r.ID, current.Completed), outcome.Reply); err != nil {
				return err
			}
			if err := outcome.Commit(); err != nil {
				return q.finish(current, taskrun.Failed, "reply saved separately; could not update Dot history")
			}
			if current.Completed == current.Steps {
				return q.finish(current, taskrun.Succeeded, "")
			}
			more = true
			return q.save(current)
		})
		if err != nil || !more {
			return err
		}
	}
	return nil
}
