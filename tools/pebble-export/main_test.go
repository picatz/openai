package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/cockroachdb/pebble/v2"
)

func TestReadOnlyExport(t *testing.T) {
	dir := t.TempDir()
	source := filepath.Join(dir, "db")
	dest := filepath.Join(dir, "out")
	db, err := pebble.Open(source, &pebble.Options{FormatMajorVersion: pebble.FormatVirtualSSTables})
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{`"old"`, `"new"`} {
		if err := db.Set([]byte(key), []byte(`{"model":"demo","req":{"role":"user","content":"question"},"resp":{"role":"assistant","content":"reply"}}`), pebble.Sync); err != nil {
			t.Fatal(err)
		}
	}
	if err := db.Close(); err != nil {
		t.Fatal(err)
	}
	if err := export(source, dest, "https://example.org/v1"); err != nil {
		t.Fatal(err)
	}
	if err := export(source, dest, "https://example.org/v1"); err == nil {
		t.Fatal("overwrote output")
	}
	b, err := os.ReadFile(filepath.Join(dest, "turn-00000002.json"))
	var archive transcript
	if err != nil || json.Unmarshal(b, &archive) != nil || archive.Endpoint != "https://example.org/v1/" || len(archive.Messages) != 2 || archive.Messages[1].Content != "reply" {
		t.Fatal(err, archive)
	}
}
