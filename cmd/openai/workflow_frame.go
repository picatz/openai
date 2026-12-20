//go:build !wasm

package main

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"image"
	"image/png"
	"io"
	"os"
)

// Read exactly one operator-selected snapshot. Decode the same bytes that
// were fingerprinted, and only after authorization.
func readFrame(path string) (string, func() (image.Image, error), error) {
	if path == "" {
		return "", nil, errors.New("computer.observe requires --frame with a reviewed, redacted PNG")
	}
	f, err := os.Open(path)
	if err != nil {
		return "", nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return "", nil, errors.New("expected a regular PNG file")
	}
	const limit = 8 << 20
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if err != nil || len(b) > limit {
		return "", nil, errors.New("expected a PNG up to 8 MiB")
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(b))
	if err != nil || cfg.Width > 4096 || cfg.Height > 4096 || cfg.Width*cfg.Height > 4096*2160 {
		return "", nil, errors.New("invalid or oversized PNG dimensions")
	}
	return fmt.Sprintf("%x", sha256.Sum256(b)), func() (image.Image, error) { return png.Decode(bytes.NewReader(b)) }, nil
}
