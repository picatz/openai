package dotrun

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/picatz/openai/internal/conversation"
)

var job = Job{Dot: "test", Model: "local", API: conversation.Chat, Timeout: time.Minute}

func queue(t *testing.T) *Queue {
	t.Helper()
	q, err := Open(t.TempDir(), "test")
	if err != nil {
		t.Fatal(err)
	}
	return q
}
func submit(t *testing.T, q *Queue, j Job, inputs ...string) Run {
	t.Helper()
	r, err := q.Enqueue(t.Context(), j, inputs)
	if err != nil {
		t.Fatal(err)
	}
	return r
}
func start(t *testing.T, q *Queue) *Worker {
	t.Helper()
	w, err := q.Start(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(w.Close)
	return w
}
func TestDrain(t *testing.T) {
	q := queue(t)
	ctx := t.Context()
	a := submit(t, q, job, "a", "b")
	b := submit(t, q, job, "skip")
	c := submit(t, q, job, "c")
	if err := q.Cancel(ctx, b.ID); err != nil {
		t.Fatal(err)
	}
	w := start(t, q)
	if _, err := q.Start(ctx); !errors.Is(err, ErrRunning) {
		t.Fatal(err)
	}
	var got string
	err := w.Serve(ctx, true, func(_ context.Context, _ Job, p string) Outcome {
		return Outcome{Reply: p, Commit: func() error { got += p; return nil }}
	})
	if err != nil || got != "abc" {
		t.Fatalf("%q %v", got, err)
	}
	rows, err := q.List(ctx, "test", 10)
	if err != nil || len(rows) != 3 || rows[0].ID != c.ID || rows[1].Status != Cancelled || rows[2].ID != a.ID || rows[2].Completed != 2 {
		t.Fatalf("%v %v", rows, err)
	}
	if reply, err := q.Reply(rows[2], 2); reply != "b" || err != nil {
		t.Fatal(reply, err)
	}
	if err := q.Cancel(ctx, a.ID); err == nil {
		t.Fatal("cancelled successful run")
	}
	if active, err := q.Active(ctx); active || err != nil {
		t.Fatal(active, err)
	}
}
func TestInterruptedNeverReplayed(t *testing.T) {
	q := queue(t)
	r := submit(t, q, job, "lost")
	w := start(t, q)
	if _, _, err := w.Next(t.Context(), false); err != nil {
		t.Fatal(err)
	}
	w.Close()
	w = start(t, q)
	if err := w.Serve(t.Context(), true, func(context.Context, Job, string) Outcome { t.Fatal("replayed"); return Outcome{} }); err != nil {
		t.Fatal(err)
	}
	got, err := q.Get(t.Context(), r.ID)
	if err != nil || got.Status != Interrupted {
		t.Fatal(got, err)
	}
	if _, err := q.Get(t.Context(), "../bad"); err == nil {
		t.Fatal("accepted invalid ID")
	}
}
func TestAbort(t *testing.T) {
	for _, action := range []string{"cancel", "deadline", "stop", "conflict"} {
		t.Run(action, func(t *testing.T) {
			q := queue(t)
			j := job
			if action == "deadline" {
				j.Timeout = 50 * time.Millisecond
			}
			r := submit(t, q, j, "first", "never")
			ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
			defer cancel()
			want := Failed
			err := start(t, q).Serve(ctx, true, func(step context.Context, _ Job, p string) Outcome {
				if p != "first" {
					t.Fatal(p)
				}
				switch action {
				case "cancel":
					want = Cancelled
					if err := q.Cancel(ctx, r.ID); err != nil {
						t.Fatal(err)
					}
				case "stop":
					want = Interrupted
					if err := q.Stop(ctx); err != nil {
						t.Fatal(err)
					}
				case "conflict":
					return Outcome{Reply: "keep", Commit: func() error { return os.ErrPermission }}
				}
				<-step.Done()
				return Outcome{Reply: "late", Commit: func() error { t.Fatal("committed after abort"); return nil }}
			})
			got, e := q.Get(ctx, r.ID)
			if err != nil || e != nil || got.Status != want {
				t.Fatal(got, err, e)
			}
			if action == "conflict" {
				if reply, e := q.Reply(got, 1); e != nil || reply != "keep" {
					t.Fatal(reply, e)
				}
			}
		})
	}
}

func TestSnapshot(t *testing.T) {
	q := queue(t)
	check := func(want Snapshot) {
		t.Helper()
		got, err := q.Snapshot(t.Context())
		if err != nil || got != want {
			t.Fatalf("snapshot=%+v want=%+v err=%v", got, want, err)
		}
	}
	submit(t, q, job, "one")
	submit(t, q, job, "two")
	check(Snapshot{Queued: 2})
	w := start(t, q)
	if _, _, err := w.Next(t.Context(), false); err != nil {
		t.Fatal(err)
	}
	check(Snapshot{Running: true, Queued: 1, Claimed: 1})
	w.Close()
	check(Snapshot{Queued: 1, Claimed: 1})
	if err := start(t, q).Serve(t.Context(), true, func(context.Context, Job, string) Outcome {
		return Outcome{Reply: "ok", Commit: func() error { return nil }}
	}); err != nil {
		t.Fatal(err)
	}
	check(Snapshot{})
}
