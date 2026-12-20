package dotrun

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPrune(t *testing.T) {
	q := queue(t)
	ctx := t.Context()
	a := submit(t, q, job, "one")
	b := submit(t, q, job, "two")
	if err := q.Cancel(ctx, a.ID); err != nil {
		t.Fatal(err)
	}
	if err := write(q.replyPath(a.ID, 1), "saved"); err != nil {
		t.Fatal(err)
	}
	done, err := q.Get(ctx, a.ID)
	if err != nil {
		t.Fatal(err)
	}
	cutoff := time.Now()
	for !cutoff.After(*done.Finished) {
		cutoff = time.Now()
	}
	for _, tc := range []struct {
		name   string
		before time.Time
		apply  bool
		want   int
	}{
		{"other", cutoff, true, 0}, {"test", *done.Finished, true, 0}, {"test", cutoff, false, 1}, {"test", cutoff, true, 1}, {"", cutoff, true, 0},
	} {
		ids, err := q.Prune(ctx, tc.name, tc.before, tc.apply)
		if err != nil || len(ids) != tc.want {
			t.Fatal(tc, ids, err)
		}
		if !tc.apply {
			if _, err := q.Get(ctx, a.ID); err != nil {
				t.Fatal(err)
			}
		}
	}
	for _, path := range []string{q.replyPath(a.ID, 1), filepath.Join(q.dir, a.ID+".input"), q.path("history", a.ID)} {
		if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
			t.Fatal(path, err)
		}
	}
	if v, err := q.Get(ctx, b.ID); err != nil || v.Status != Queued {
		t.Fatal(v, err)
	}
}
