// Command pebble-export recovers text turns from a legacy chat cache.
// Its separate module keeps the migration dependency out of the CLI.
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"

	"github.com/cockroachdb/pebble/v2"
)

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type transcript struct {
	Version  int       `json:"version"`
	API      string    `json:"api"`
	Endpoint string    `json:"endpoint"`
	Model    string    `json:"model"`
	Messages []message `json:"messages"`
}

func main() {
	home, err := os.UserHomeDir()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	path := flag.String("cache", filepath.Join(home, ".openai-cli-chat-pebble-storage-cache"), "Old chat database")
	dest := flag.String("out", "", "New private output directory")
	endpoint := flag.String("endpoint", "", "Destination API base URL for later offline imports")
	flag.Parse()
	if err := export(*path, *dest, *endpoint); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func export(path, dest, endpoint string) error {
	u, err := url.Parse(endpoint)
	if err != nil || u.Scheme != "http" && u.Scheme != "https" || u.Hostname() == "" || u.User != nil || u.RawQuery != "" || u.Fragment != "" || u.ForceQuery || dest == "" {
		return errors.New("provide --out and a trusted --endpoint without credentials, query or fragment")
	}
	db, err := pebble.Open(path, &pebble.Options{ReadOnly: true, ErrorIfNotExists: true})
	if err != nil {
		return err
	}
	defer db.Close()
	iter, err := db.NewIter(nil)
	if err != nil {
		return err
	}
	defer iter.Close()
	if err := os.Mkdir(dest, 0700); err != nil {
		return err
	}
	n := 0
	for ok := iter.First(); ok; ok = iter.Next() {
		var pair struct {
			Model string  `json:"model"`
			Req   message `json:"req"`
			Resp  message `json:"resp"`
		}
		raw, err := iter.ValueAndErr()
		if err != nil {
			return err
		}
		if json.Unmarshal(raw, &pair) != nil || strings.TrimSpace(pair.Model) == "" || pair.Req.Role != "user" || pair.Resp.Role != "assistant" {
			return fmt.Errorf("unsupported cache entry after %d exported turns; original cache unchanged", n)
		}
		data, err := json.Marshal(transcript{1, "chat", strings.TrimRight(endpoint, "/") + "/", pair.Model, []message{pair.Req, pair.Resp}})
		if err != nil {
			return err
		}
		if len(data) > 8<<20 {
			return errors.New("turn exceeds the 8 MiB import limit")
		}
		f, err := os.OpenFile(filepath.Join(dest, fmt.Sprintf("turn-%08d.json", n+1)), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			return err
		}
		_, writeErr := f.Write(data)
		if err := errors.Join(writeErr, f.Close()); err != nil {
			return err
		}
		n++
	}
	if err := iter.Error(); err != nil {
		return err
	}
	_, err = fmt.Fprintf(os.Stderr, "Exported %d separate text turns. Review before importing.\n", n)
	return err
}
