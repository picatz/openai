package conversation

import (
	"errors"
	"regexp"
	"strings"
	"unicode/utf8"
)

const MaxFileBytes = 1 << 20
const MaxFiles = 32

// Keys are labels. They are never resolved against the host filesystem.
var fileName = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`)

// Older clients must refuse to rewrite records containing unknown file data.
func (s Session) storageVersion() int {
	if len(s.Files) > 0 {
		return 2
	}
	return 1
}

func (s Session) validateFiles() error {
	if len(s.Files) > MaxFiles {
		return errors.New("too many local files")
	}
	for name, text := range s.Files {
		if !fileName.MatchString(name) {
			return errors.New("use a file label starting with a letter or digit and up to 128 ASCII letters, digits, dots, underscores or hyphens")
		}
		if len(text) > MaxFileBytes || !utf8.ValidString(text) || strings.ContainsRune(text, 0) {
			return errors.New("expected UTF-8 text without NUL, up to 1 MiB")
		}
	}
	return nil
}
