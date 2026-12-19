package main

import (
	"syscall/js"

	"github.com/picatz/openai/internal/conversation"
)

func init() {
	// Check for the capability without invoking a potentially blocked getter.
	if js.Global().Get("Reflect").Call("has", js.Global(), "indexedDB").Bool() {
		browserDots = func() (dotStore, error) { return conversation.IndexedDB{}, nil }
	}
}
