//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd && !solaris && !windows

package filelock

import "os"

func tryLock(*os.File) error { return os.ErrInvalid }
