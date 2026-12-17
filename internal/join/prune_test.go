package join

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// pruneFixture makes each path, home/... or store/..., with a 1 kB model in it, and returns where each is.
func pruneFixture(t *testing.T, home, store string, paths ...[]string) func(string) string {
	t.Helper()
	root := map[string]string{"home": home, "store": store}
	at := func(path string) string {
		top, rest, _ := strings.Cut(path, "/")
		return filepath.Join(root[top], filepath.FromSlash(rest))
	}
	for _, group := range paths {
		for _, path := range group {
			if err := os.MkdirAll(at(path), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(at(path), "model.safetensors"), make([]byte, 1000), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	return at
}

func checkPruned(t *testing.T, at func(string) string, gone, kept []string) {
	t.Helper()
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
}

// Once a round's merge is agreed, nothing reads an earlier round again, so an identity deletes what earlier
// rounds left in its models, its exports and fetched copies, and the store; once a segment's round 0
// is agreed, the same goes for the segment before it, all but its final merge in the store.
func TestPruneDeletesWhatEarlierRoundsAndTheSegmentBeforeLeft(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(home, "clone", "runs", "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0039-merge"}}}
	gone := []string{
		"home/models/waldo-code-2-r0000-all-alice",
		"home/models/waldo-code-2-r0000-merge-0123456789ab",
		"home/work/code-2/exports/waldo-code-2-r0000-merge",
		"home/work/code-2/fetched/bob/waldo-code-2-r0000-merge",
		"store/code-2/alice/waldo-code-2-r0000-merge",
		"store/code-2/bob/waldo-code-2-r0000-go-bob",                  // another's, as waldo-join fetched it into this store
		"store/code-2/r2026/waldo-code-2-r0000-go-r2026-0123456789ab", // an identity whose name reads like a round
		// the segment before: its models, its work and the plan base's fetched copy, its store copies
		"home/models/waldo-code-1-r0039-merge-0123456789ab",
		"home/models/waldo-code-1-r0038-go-alice",
		"home/work/code-1/exports/waldo-code-1-r0039-merge",
		"home/work/code-2/fetched/_plan/waldo-code-1-r0039-merge",
		"store/code-1/alice/waldo-code-1-r0038-merge",
		"store/code-1/bob/waldo-code-1-r0038-go-bob",
	}
	kept := []string{
		"home/models/waldo-code-2-r0001-merge-0123456789ab",
		"home/models/waldo-code-2-r0001-go-bob-0123456789ab",
		"home/models/waldo-code-2-r0002-go-alice",
		"home/work/code-2/exports/waldo-code-2-r0001-merge",
		"home/work/code-2/fetched/bob/waldo-code-2-r0001-merge",
		"store/code-2/alice/waldo-code-2-r0001-merge",
		"store/code-1/alice/waldo-code-1-r0039-merge", // the segment's final merge: the next one's base
		"store/code-2/bob/waldo-code-2-r0001-go-bob",
		"home/models/waldo-other-r0000-merge", // another series
	}
	if err := os.MkdirAll(joiner.runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	at := pruneFixture(t, home, store, gone, kept)
	state := State{Rounds: []Round{{Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {}}}

	joiner.prune(state)

	checkPruned(t, at, gone, kept)
	if want := "pruned round 0 and code-1: 13.0 kB\n"; log.String() != want {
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
	if err := os.MkdirAll(joiner.runDir, 0o755); err != nil {
		t.Fatal(err)
	}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
	if want := "pruned code-1: 5.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
}

// A run may start from a merge of a run still going, one with rounds past it in the runs repo: what that run reads
// from its base on stays, in the store others share and in this identity's home, and only rounds before the base go.
func TestPruneLeavesARunStillGoingPastTheBase(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	runs := filepath.Join(home, "clone", "runs")
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(runs, "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0003-merge"}}}
	if err := os.MkdirAll(roundDir(filepath.Join(runs, "code-1"), 4), 0o755); err != nil {
		t.Fatal(err)
	}
	gone := []string{
		"store/code-1/bob/waldo-code-1-r0002-merge",
		"home/models/waldo-code-1-r0002-go-alice",
	}
	kept := []string{
		"store/code-1/bob/waldo-code-1-r0003-python-bob",
		"store/code-1/dave/waldo-code-1-r0004-merge-0123456789ab",
		"store/code-1/bob/waldo-code-1-r0005-python-bob",
		"home/models/waldo-code-1-r0004-merge-0123456789ab",
		"home/work/code-1/exports/waldo-code-1-r0005-go-alice",
	}
	base := []string{"store/code-1/bob/waldo-code-1-r0003-merge-0123456789ab"}
	at := pruneFixture(t, home, store, gone, kept, base)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, append(kept, base...))
	if want := "pruned code-1: 2.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}

	// Once whoever ended it says so, whatever rounds it had begun, the rest of it goes, all but the base in the store.
	if err := os.WriteFile(filepath.Join(runs, "code-1", EndedFile), []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	log.Reset()
	joiner.prune(State{Rounds: []Round{{}}})
	checkPruned(t, at, kept, base)
	if want := "pruned code-1: 5.0 kB\n"; log.String() != want {
		t.Errorf("once ended, logged %q, want %q", log.String(), want)
	}
}

// A run file edited in place to a new name starts a new segment in the same directory, from the old one's merge:
// the old segment's work goes, this one's, under its own name, stays.
func TestPruneKeepsTheRunsOwnWorkWhenItsDirectoryHadTheRunBefore(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(home, "clone", "runs", "code"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-r0009-merge"}}}
	gone := []string{"home/work/code/exports/waldo-code-r0009-go-alice"}
	at := pruneFixture(t, home, store, gone)
	own := filepath.Join(joiner.workDir(), "fetched", "bob", "waldo-code-2-r0004-merge-0123456789ab") // round 5's base
	if err := os.MkdirAll(own, 0o755); err != nil {
		t.Fatal(err)
	}

	joiner.prune(State{Rounds: []Round{{Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {}}})

	checkPruned(t, at, gone, nil)
	if _, err := os.Stat(own); err != nil {
		t.Errorf("this run's own work: %v", err)
	}
}

// Every ended segment goes, not only the one this run's base came from: segments two or more back, and an
// experiment's arm, leave nothing in the models, the work or the store, all but a merge a live run starts from.
func TestPruneDeletesEveryEndedSegmentAllButALiveRunsBase(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	runs := filepath.Join(home, "clone", "runs")
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(runs, "code-7"),
		plan: Plan{Name: "code-7", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-6-r0003-merge"}}}
	for run, base := range map[string]string{"code-3": "", "code-4": "waldo-code-3-r0003-merge", "code-5": "waldo-code-4-r0003-merge",
		"diloco-1": "waldo-code-4-r0003-merge", "code-6": "waldo-diloco-1-r0003-merge", "diloco-2": "waldo-code-5-r0003-merge",
		"code-7": "waldo-code-6-r0003-merge"} {
		file := "join:\n  name: " + run + "\n"
		if base != "" {
			file += "  base:\n    model: " + base + "\n"
		}
		if err := os.MkdirAll(filepath.Join(runs, run), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(runs, run, RunFile), []byte(file), 0o644); err != nil {
			t.Fatal(err)
		}
		if run != "diloco-2" && run != "code-7" {
			if err := os.WriteFile(filepath.Join(runs, run, EndedFile), []byte("{}\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	gone := []string{
		"home/models/waldo-code-3-r0003-merge-0123456789ab",
		"home/models/waldo-code-4-r0002-merge-0123456789ab",
		"home/models/waldo-code-4-r0003-mix-1-alice",
		"home/models/waldo-code-5-r0003-mix-2-alice",
		"home/models/waldo-diloco-1-r0003-merge-0123456789ab",
		"home/work/code-5/exports/waldo-code-5-r0003-mix-2-alice",
		"home/work/code-5/fetched/bob/waldo-code-5-r0002-merge",
		"home/work/diloco-1/exports/waldo-diloco-1-r0003-merge",
		"store/code-4/bob/waldo-code-4-r0003-merge",
		"store/code-5/bob/waldo-code-5-r0003-mix-1-bob",
		"store/diloco-1/alice/waldo-diloco-1-r0003-merge",
	}
	kept := []string{
		"home/models/waldo-code-5-r0003-merge-0123456789ab", // diloco-2, still live, starts from it
		"home/work/code-5/exports/waldo-code-5-r0003-merge",
		"store/code-5/bob/waldo-code-5-r0003-merge",
		"home/models/waldo-code-6-r0003-merge-0123456789ab", // this run's round 0 trains from it
		"home/models/waldo-code-7-r0000-mix-1-alice",
		"home/models/waldo-diloco-2-r0000-mix-1-alice",
		"store/diloco-2/bob/waldo-diloco-2-r0000-mix-1-bob",
		"home/models/waldo-other-r0000-merge", // no run of that name in this runs repo
	}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
	for _, run := range []string{"code-3", "code-4", "diloco-1"} {
		if _, err := os.Stat(filepath.Join(home, "work", run)); !os.IsNotExist(err) {
			t.Errorf("work/%s is still there", run)
		}
	}
	if want := "pruned code-3, code-4, code-5 and diloco-1: 11.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
	log.Reset()
	joiner.prune(State{Rounds: []Round{{}}})
	if log.Len() != 0 {
		t.Errorf("a second prune found more: %q", log.String())
	}
}

// A first segment starts from no base, and still prunes the runs beside it that have ended.
func TestPruneDeletesAnEndedRunBesideAFirstSegment(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	runs := filepath.Join(home, "clone", "runs")
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(runs, "code-1"),
		plan: Plan{Name: "code-1", Store: "file://" + store}}
	for _, run := range []string{"code-1", "py-hello"} {
		if err := os.MkdirAll(filepath.Join(runs, run), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(runs, "py-hello", EndedFile), []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	gone := []string{"home/models/waldo-py-hello-r0004-merge-0123456789ab", "store/py-hello/bob/waldo-py-hello-r0004-merge"}
	kept := []string{"home/models/waldo-code-1-r0000-go-alice"}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
	if want := "pruned py-hello: 2.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
}
