package join

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Once a round's merge is agreed, nothing reads an earlier round again, so an identity deletes what earlier
// rounds left in its models, its exports and fetched copies, and the store; once a segment's round 0
// is agreed, the same goes for the segment before it, all but its final merge in the store.
func TestPruneDeletesWhatEarlierRoundsAndTheSegmentBeforeLeft(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(home, "clone", "runs", "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0039-merge"}}}
	paths := func(names ...string) []string { return names }
	gone := paths(
		"home/models/waldo-code-2-r0000-all-alice",
		"home/models/waldo-code-2-r0000-merge-0123456789ab",
		"home/work/code-2/exports/waldo-code-2-r0000-merge",
		"home/work/code-2/fetched/bob/waldo-code-2-r0000-merge",
		"store/code-2/alice/waldo-code-2-r0000-merge",
		"store/code-2/bob/waldo-code-2-r0000-go-bob", // another's, as waldo-join fetched it into this store
		// the segment before: its models, its work and the plan base's fetched copy, its store copies
		"home/models/waldo-code-1-r0039-merge-0123456789ab",
		"home/models/waldo-code-1-r0038-go-alice",
		"home/work/code-1/exports/waldo-code-1-r0039-merge",
		"home/work/code-2/fetched/_plan/waldo-code-1-r0039-merge",
		"store/code-1/alice/waldo-code-1-r0038-merge",
		"store/code-1/bob/waldo-code-1-r0038-go-bob",
	)
	kept := paths(
		"home/models/waldo-code-2-r0001-merge-0123456789ab",
		"home/models/waldo-code-2-r0001-go-bob-0123456789ab",
		"home/models/waldo-code-2-r0002-go-alice",
		"home/work/code-2/exports/waldo-code-2-r0001-merge",
		"home/work/code-2/fetched/bob/waldo-code-2-r0001-merge",
		"store/code-2/alice/waldo-code-2-r0001-merge",
		"store/code-1/alice/waldo-code-1-r0039-merge", // the segment's final merge: the next one's base
		"store/code-2/bob/waldo-code-2-r0001-go-bob",
		"home/models/waldo-other-r0000-merge", // another series
	)
	root := map[string]string{"home": home, "store": store}
	at := func(path string) string {
		top, rest, _ := strings.Cut(path, "/")
		return filepath.Join(root[top], filepath.FromSlash(rest))
	}
	for _, path := range append(append([]string{}, gone...), kept...) {
		if err := os.MkdirAll(at(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(at(path), "model.safetensors"), make([]byte, 1000), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	state := State{Rounds: []Round{{Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {}}}

	joiner.prune(state)

	for _, path := range gone {
		if _, err := os.Stat(at(path)); !os.IsNotExist(err) {
			t.Errorf("%s is still there", path)
		}
	}
	for _, path := range kept {
		if _, err := os.Stat(at(path)); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
	if want := "pruned round 0 and code-1: 12.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
	log.Reset()
	joiner.prune(state)
	if log.Len() != 0 {
		t.Errorf("a second prune found more: %q", log.String())
	}
}

// A segment trains from the one before's final merge, so once it runs, nothing reads the rest of the segment before:
// its earlier rounds and its last round's units go before this run's round 0 is agreed, the final merge after.
func TestPruneDeletesTheSegmentBeforeAllButItsFinalMergeOnceTheNextRuns(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(home, "clone", "runs", "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0004-merge"}}}
	gone := []string{
		"home/models/waldo-code-1-r0003-merge-0123456789ab",
		"home/models/waldo-code-1-r0004-python-alice",
		"home/work/code-1/exports/waldo-code-1-r0004-python-alice",
		"store/code-1/alice/waldo-code-1-r0004-python-alice",
		"store/code-1/bob/waldo-code-1-r0003-merge",
	}
	kept := []string{
		"home/models/waldo-code-1-r0004-merge-0123456789ab", // round 0 trains from it
		"home/work/code-2/fetched/_plan/waldo-code-1-r0004-merge",
		"home/models/waldo-code-2-r0000-go-alice",
		"store/code-1/bob/waldo-code-1-r0004-merge",
	}
	root := map[string]string{"home": home, "store": store}
	at := func(path string) string {
		top, rest, _ := strings.Cut(path, "/")
		return filepath.Join(root[top], filepath.FromSlash(rest))
	}
	for _, path := range append(append([]string{}, gone...), kept...) {
		if err := os.MkdirAll(at(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(at(path), "model.safetensors"), make([]byte, 1000), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	joiner.prune(State{Rounds: []Round{{}}})

	for _, path := range gone {
		if _, err := os.Stat(at(path)); !os.IsNotExist(err) {
			t.Errorf("%s is still there", path)
		}
	}
	for _, path := range kept {
		if _, err := os.Stat(at(path)); err != nil {
			t.Errorf("%s: %v", path, err)
		}
	}
	if want := "pruned code-1: 5.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
}
