package dotrun

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Prune selects terminal records strictly before a fixed cutoff. Remove the
// index last so an interrupted deletion can be retried with the same cutoff.
func (q *Queue) Prune(ctx context.Context, dot string, before time.Time, apply bool) ([]string, error) {
	ids := []string{}
	if before.IsZero() || before.After(time.Now()) {
		return nil, errors.New("expected a cutoff in the past")
	}
	err := q.locked(ctx, func() error {
		entries, err := os.ReadDir(filepath.Join(q.dir, "history"))
		if err != nil {
			return err
		}
		for _, e := range entries {
			if err := ctx.Err(); err != nil {
				return err
			}
			id, ok := strings.CutSuffix(e.Name(), ".json")
			if !ok || !validID.MatchString(id) || !e.Type().IsRegular() {
				continue
			}
			var r Run
			if err := read(q.path("history", id), &r, 64<<10); err != nil {
				return err
			}
			if r.ID != id || r.Finished == nil || !r.Finished.Before(before) || dot != "" && r.Dot != dot {
				continue
			}
			switch r.Status {
			case Succeeded, Failed, Interrupted, Cancelled:
			default:
				continue
			}
			if _, err := os.Lstat(q.path("pending", id)); !errors.Is(err, os.ErrNotExist) {
				return fmt.Errorf("cannot confirm %s is inactive", id)
			}
			ids = append(ids, id)
		}
		if !apply {
			return nil
		}
		for _, id := range ids {
			if err := ctx.Err(); err != nil {
				return err
			}
			paths := []string{filepath.Join(q.dir, id+".input")}
			for i := 1; i <= 8; i++ {
				paths = append(paths, q.replyPath(id, i))
			}
			paths = append(paths, q.path("history", id))
			for _, path := range paths {
				if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
					return fmt.Errorf("prune %s: %w", id, err)
				}
			}
		}
		return nil
	})
	return ids, err
}
