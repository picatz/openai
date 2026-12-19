//go:build !wasm && !unix && !windows

package main

import (
	"errors"
	"os/exec"
)

func detach(*exec.Cmd) error {
	return errors.New("detached workers are unavailable here; run daemon serve")
}
