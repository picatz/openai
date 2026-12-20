package decisions

import (
	"strings"
	"testing"
)

func TestDecodeBatch(t *testing.T) {
	for _, raw := range []string{`{"model":"a","model":"b","questions":[{"type":"predicate","name":"x","instructions":"q"}]}`, `{"model":"a","questions":[{"type":"predicate","name":"x","instructions":"q"}],"input":"other"}`, `{"model":"a","questions":[]}`, strings.Repeat(" ", 65537)} {
		if _, err := DecodeBatch(strings.NewReader(raw)); err == nil {
			t.Fatal("accepted invalid batch")
		}
	}
}
