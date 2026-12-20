package conversation

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"syscall/js"
)

// IndexedDB stores named conversations within the embedding page's origin.
// Each operation owns its connection. Never hold a transaction across an API call.
type IndexedDB struct{}

const databaseName = "picatz-openai"
const objectStore = "dots"

var errDatabase = errors.New("IndexedDB unavailable or transaction failed; check site storage permissions and quota")

// Browsers may throw synchronously for blocked storage and inactive transactions.
func browserCall(fn func()) (err error) {
	defer func() {
		if v := recover(); v != nil {
			if _, ok := v.(js.Error); !ok {
				panic(v)
			}
			err = errDatabase
		}
	}()
	fn()
	return nil
}

func listen(target js.Value, name string, fn func()) func() {
	cb := js.FuncOf(func(js.Value, []js.Value) any { fn(); return nil })
	target.Set(name, cb)
	return func() { target.Set(name, js.Null()); cb.Release() }
}

func openDatabase() (db js.Value, err error) {
	var request js.Value
	if err = browserCall(func() {
		request = js.Global().Get("Reflect").Call("get", js.Global(), "indexedDB").Call("open", databaseName, 1)
	}); err != nil {
		return
	}
	done := make(chan error, 1)
	defer listen(request, "onupgradeneeded", func() {
		request.Get("result").Call("createObjectStore", objectStore)
	})()
	defer listen(request, "onsuccess", func() { done <- nil })()
	defer listen(request, "onerror", func() { done <- errDatabase })()
	if err = <-done; err == nil {
		db = request.Get("result")
	}
	return
}

// The revision check and put must both run in the same readwrite transaction.
// IndexedDB only accepts new requests while the event callback is active.
func transaction(mode string, start func(js.Value) js.Value, success func(js.Value, js.Value) error) error {
	db, err := openDatabase()
	if err != nil {
		return err
	}
	defer db.Call("close")
	var tx, store, request js.Value
	if err := browserCall(func() {
		tx = db.Call("transaction", objectStore, mode)
		store = tx.Call("objectStore", objectStore)
		request = start(store)
	}); err != nil {
		return err
	}
	done := make(chan error, 1)
	var failure error
	defer listen(tx, "oncomplete", func() { done <- failure })()
	defer listen(tx, "onabort", func() { done <- errDatabase })()
	defer listen(request, "onsuccess", func() {
		if err := browserCall(func() { failure = success(store, request.Get("result")) }); err != nil {
			failure = err
		}
	})()
	return <-done
}

func browserSession(id string, value js.Value) (Session, error) {
	if value.IsUndefined() {
		return Session{}, os.ErrNotExist
	}
	if !validName.MatchString(id) || value.Type() != js.TypeString {
		return Session{}, errors.New("invalid stored Dot")
	}
	return decodeSession(id, []byte(value.String()))
}

func (IndexedDB) Load(id string) (s Session, err error) {
	if !validName.MatchString(id) {
		return Session{}, fmt.Errorf("invalid Dot name %q", id)
	}
	err = transaction("readonly", func(store js.Value) js.Value { return store.Call("get", id) }, func(_ js.Value, v js.Value) error {
		var e error
		s, e = browserSession(id, v)
		return e
	})
	return
}

func (IndexedDB) Save(s *Session) error {
	if !validName.MatchString(s.ID) {
		return fmt.Errorf("invalid Dot name %q", s.ID)
	}
	next, data, err := encodeNext(s)
	if err != nil {
		return err
	}
	err = transaction("readwrite", func(store js.Value) js.Value { return store.Call("get", s.ID) }, func(store, v js.Value) error {
		if !v.IsUndefined() {
			current, err := browserSession(s.ID, v)
			if err != nil {
				return err
			}
			if current.Revision != s.Revision || !current.Created.Equal(s.Created) {
				return ErrConflict
			}
		} else if s.Revision != 0 {
			return ErrConflict
		}
		store.Call("put", string(data), s.ID)
		return nil
	})
	if err == nil {
		*s = next
	}
	return err
}

func (IndexedDB) List() ([]Session, error) {
	var skipped PartialListError
	var rows []Session
	err := transaction("readonly", func(store js.Value) js.Value { return store.Call("openCursor") }, func(_ js.Value, c js.Value) error {
		if c.IsNull() || c.IsUndefined() {
			return nil
		}
		s, err := browserSession(c.Get("key").String(), c.Get("value"))
		if err != nil {
			skipped++
		} else {
			rows = append(rows, s)
		}
		c.Call("continue")
		return nil
	})
	if err != nil {
		return nil, err
	}
	slices.SortFunc(rows, func(a, b Session) int { return b.Updated.Compare(a.Updated) })
	if skipped > 0 {
		return rows, skipped
	}
	return rows, nil
}

// Delete checks identity and revision in the transaction that removes the Dot.
func (IndexedDB) Delete(expected Session) error {
	if !validName.MatchString(expected.ID) {
		return fmt.Errorf("invalid Dot name %q", expected.ID)
	}
	return transaction("readwrite", func(store js.Value) js.Value { return store.Call("get", expected.ID) }, func(store, v js.Value) error {
		current, err := browserSession(expected.ID, v)
		if err != nil {
			return err
		}
		if current.Revision != expected.Revision || !current.Created.Equal(expected.Created) {
			return ErrConflict
		}
		store.Call("delete", expected.ID)
		return nil
	})
}
