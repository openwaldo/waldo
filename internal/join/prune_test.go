package join

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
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
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0039-merge-0123456789ab"}}}
	gone := []string{
		"home/models/waldo-code-2-r0000-all-alice",
		"home/models/waldo-code-2-r0000-merge-0123456789ab",
		"home/work/code-2/exports/waldo-code-2-r0000-merge-0123456789ab",
		"home/work/code-2/fetched/bob/waldo-code-2-r0000-merge-0123456789ab",
		"store/code-2/alice/waldo-code-2-r0000-merge-0123456789ab",
		"store/code-2/bob/waldo-code-2-r0000-go-bob",                  // another's, as waldo-join fetched it into this store
		"store/code-2/r2026/waldo-code-2-r0000-go-r2026-0123456789ab", // an identity whose name reads like a round
		// the segment before: its models, its work and the plan base's fetched copy, its store copies
		"home/models/waldo-code-1-r0039-merge-0123456789ab",
		"home/models/waldo-code-1-r0038-go-alice",
		"home/work/code-1/exports/waldo-code-1-r0039-merge-0123456789ab",
		"home/work/code-2/fetched/_plan/waldo-code-1-r0039-merge-0123456789ab",
		"store/code-1/alice/waldo-code-1-r0038-merge-0123456789ab",
		"store/code-1/bob/waldo-code-1-r0038-go-bob",
	}
	kept := []string{
		"home/models/waldo-code-2-r0001-merge-0123456789ab",
		"home/models/waldo-code-2-r0001-go-bob-0123456789ab",
		"home/models/waldo-code-2-r0002-go-alice",
		"home/work/code-2/exports/waldo-code-2-r0001-merge-0123456789ab",
		"home/work/code-2/fetched/bob/waldo-code-2-r0001-merge-0123456789ab",
		"store/code-2/alice/waldo-code-2-r0001-merge-0123456789ab",
		"store/code-1/alice/waldo-code-1-r0039-merge-0123456789ab", // the segment's final merge: the next one's base
		"store/code-2/bob/waldo-code-2-r0001-go-bob",
		"home/models/waldo-other-r0000-merge-0123456789ab", // another series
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
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0004-merge-0123456789ab"}}}
	gone := []string{
		"home/models/waldo-code-1-r0003-merge-0123456789ab",
		"home/models/waldo-code-1-r0004-python-alice",
		"home/work/code-1/exports/waldo-code-1-r0004-python-alice",
		"store/code-1/alice/waldo-code-1-r0004-python-alice",
		"store/code-1/bob/waldo-code-1-r0003-merge-0123456789ab",
	}
	kept := []string{
		"home/models/waldo-code-1-r0004-merge-0123456789ab", // round 0 trains from it
		"home/work/code-2/fetched/_plan/waldo-code-1-r0004-merge-0123456789ab",
		"home/models/waldo-code-2-r0000-go-alice",
		"store/code-1/bob/waldo-code-1-r0004-merge-0123456789ab",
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
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0003-merge-0123456789ab"}}}
	if err := os.MkdirAll(roundDir(filepath.Join(runs, "code-1"), 4), 0o755); err != nil {
		t.Fatal(err)
	}
	gone := []string{
		"store/code-1/bob/waldo-code-1-r0002-merge-0123456789ab",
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
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-r0009-merge-0123456789ab"}}}
	if err := os.MkdirAll(joiner.runDir, 0o755); err != nil {
		t.Fatal(err)
	}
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
		plan: Plan{Name: "code-7", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-6-r0003-merge-0123456789ab"}}}
	for run, base := range map[string]string{"code-3": "", "code-4": "waldo-code-3-r0003-merge-0123456789ab", "code-5": "waldo-code-4-r0003-merge-0123456789ab",
		"diloco-1": "waldo-code-4-r0003-merge-0123456789ab", "code-6": "waldo-diloco-1-r0003-merge-0123456789ab", "diloco-2": "waldo-code-5-r0003-merge-0123456789ab",
		"code-7": "waldo-code-6-r0003-merge-0123456789ab"} {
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
		"home/work/code-5/fetched/bob/waldo-code-5-r0002-merge-0123456789ab",
		"home/work/diloco-1/exports/waldo-diloco-1-r0003-merge-0123456789ab",
		"store/code-4/bob/waldo-code-4-r0003-merge-0123456789ab",
		"store/code-5/bob/waldo-code-5-r0003-mix-1-bob",
		"store/diloco-1/alice/waldo-diloco-1-r0003-merge-0123456789ab",
	}
	kept := []string{
		"home/models/waldo-code-5-r0003-merge-0123456789ab", // diloco-2, still live, starts from it
		"home/work/code-5/exports/waldo-code-5-r0003-merge-0123456789ab",
		"store/code-5/bob/waldo-code-5-r0003-merge-0123456789ab",
		"home/models/waldo-code-6-r0003-merge-0123456789ab", // this run's round 0 trains from it
		"home/models/waldo-code-7-r0000-mix-1-alice",
		"home/models/waldo-diloco-2-r0000-mix-1-alice",
		"store/diloco-2/bob/waldo-diloco-2-r0000-mix-1-bob",
		"home/models/waldo-other-r0000-merge-0123456789ab", // no run of that name in this runs repo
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
	writeRuns(t, runs, map[string]string{"code-1": "", "py-hello": ""}, []string{"py-hello"}, nil)
	gone := []string{"home/models/waldo-py-hello-r0003-merge-0123456789ab", "store/py-hello/bob/waldo-py-hello-r0004-go-bob"}
	kept := []string{"home/models/waldo-code-1-r0000-go-alice",
		"store/py-hello/bob/waldo-py-hello-r0004-merge-0123456789ab", // nothing starts from py-hello yet: its final merge is its line's latest
		"home/models/waldo-py-hello-r0004-merge-0123456789ab"}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
	if want := "pruned py-hello: 2.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
}

// writeRuns writes each run's run file in a directory of its own, named as the run unless dirs names another, with
// its base and, when ended, EndedFile beside it.
func writeRuns(t *testing.T, runs string, bases map[string]string, ended []string, dirs map[string]string) {
	t.Helper()
	for run, base := range bases {
		directory := filepath.Join(runs, run)
		if dir, ok := dirs[run]; ok {
			directory = filepath.Join(runs, dir)
		}
		file := "join:\n  name: " + run + "\n"
		if base != "" {
			file += "  base:\n    model: " + base + "\n"
		}
		if err := os.MkdirAll(directory, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(directory, RunFile), []byte(file), 0o644); err != nil {
			t.Fatal(err)
		}
		if slices.Contains(ended, run) {
			if err := os.WriteFile(filepath.Join(directory, EndedFile), []byte("{}\n"), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
}

// A base whose run part is "." or ".." names no run: nothing goes outside this run's own rounds, not the home it would
// climb to.
func TestPruneTakesOnlyARunNameFromTheBase(t *testing.T) {
	for _, base := range []string{"waldo-..-r0001-merge-0123456789ab", "waldo-.-r0001-merge-0123456789ab"} {
		home, store := t.TempDir(), t.TempDir()
		var log bytes.Buffer
		joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(home, "clone", "runs", "code-2"),
			plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: base}}}
		if err := os.MkdirAll(joiner.runDir, 0o755); err != nil {
			t.Fatal(err)
		}
		kept := []string{"home/identity", "home/work/code-2/exports/waldo-code-2-r0000-go-alice"}
		at := pruneFixture(t, home, store, kept)

		joiner.prune(State{Rounds: []Round{{}}})

		checkPruned(t, at, nil, kept)
		if log.Len() != 0 {
			t.Errorf("%s: logged %q", base, log.String())
		}
	}
}

// A live run may start from any decided merge of another run: what it starts from stays, in the models and the store,
// whether that merge is one of this run's own earlier rounds or the segment before's.
func TestPruneKeepsEveryLiveRunsBase(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	runs := filepath.Join(home, "clone", "runs")
	// code-1 goes on at round 5; fork starts from its round 3. b and c both start from a, which isn't going on.
	writeRuns(t, runs, map[string]string{"code-1": "", "fork": "waldo-code-1-r0003-merge-0123456789ab", "a": "",
		"b": "waldo-a-r0005-merge-0123456789ab", "c": "waldo-a-r0003-merge-0123456789ab"}, nil, nil)
	kept := []string{
		"store/code-1/bob/waldo-code-1-r0003-merge-0123456789ab",
		"home/models/waldo-code-1-r0003-merge-0123456789ab",
		"store/a/bob/waldo-a-r0003-merge-0123456789ab",
		"home/models/waldo-a-r0003-merge-0123456789ab",
	}
	gone := []string{"store/code-1/bob/waldo-code-1-r0002-merge-0123456789ab", "store/a/bob/waldo-a-r0002-merge-0123456789ab"}
	at := pruneFixture(t, home, store, gone, kept)
	merged := Round{Merge: &MergeRecord{}}

	(&Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "code-1"),
		plan: Plan{Name: "code-1", Store: "file://" + store}}).prune(State{Rounds: []Round{merged, merged, merged, merged, merged, {}}})
	(&Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "b"),
		plan: Plan{Name: "b", Store: "file://" + store, Base: &PlanBase{Model: "waldo-a-r0005-merge-0123456789ab"}}}).prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
}

// A run's directory needn't carry its name (a run file edited in place to a new name keeps the old directory): runs
// are known by the names their run files give, so one still going in another directory keeps its rounds past the
// base, and an ended one there goes.
func TestPruneKnowsRunsByTheirRunFilesNames(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	runs := filepath.Join(home, "clone", "runs")
	writeRuns(t, runs, map[string]string{"code-1": "", "old": "", "code-2": "waldo-code-1-r0003-merge-0123456789ab"}, []string{"old"},
		map[string]string{"code-1": "exp", "old": "code-1-was"})
	if err := os.MkdirAll(roundDir(filepath.Join(runs, "exp"), 4), 0o755); err != nil {
		t.Fatal(err)
	}
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(runs, "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0003-merge-0123456789ab"}}}
	kept := []string{"store/code-1/bob/waldo-code-1-r0004-merge-0123456789ab", "home/work/code-1/exports/waldo-code-1-r0005-go-alice"}
	gone := []string{"home/models/waldo-old-r0001-merge-0123456789ab"}
	kept = append(kept, "home/models/waldo-old-r0002-merge-0123456789ab") // old's latest merge, which nothing starts from
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
	if want := "pruned old: 1.0 kB\n"; log.String() != want {
		t.Errorf("logged %q, want %q", log.String(), want)
	}
}

// A run file that can't be read may name a live run's base, so a pass that meets one deletes nothing.
func TestPruneDeletesNothingBesideARunFileItCannotRead(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	var log bytes.Buffer
	runs := filepath.Join(home, "clone", "runs")
	writeRuns(t, runs, map[string]string{"code-1": "", "code-2": ""}, []string{"code-1"}, nil)
	if err := os.MkdirAll(filepath.Join(runs, "broken"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runs, "broken", RunFile), []byte("join: [\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	joiner := &Joiner{Home: home, Identity: "alice", Log: &log, runDir: filepath.Join(runs, "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store}}
	kept := []string{"home/models/waldo-code-1-r0003-merge-0123456789ab", "home/models/waldo-code-2-r0000-merge-0123456789ab"}
	at := pruneFixture(t, home, store, kept)

	joiner.prune(State{Rounds: []Round{{Merge: &MergeRecord{}}, {Merge: &MergeRecord{}}, {}}})

	checkPruned(t, at, nil, kept)
	if !strings.Contains(log.String(), "broken") {
		t.Errorf("logged %q", log.String())
	}
}

// An ended run nothing starts from is the latest in its line: its last merge stays, in the models and the store, for
// whoever plans the next segment from it. Once a run starts from it, it goes whole.
func TestPruneKeepsTheLatestFinalMergeOfALine(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	runs := filepath.Join(home, "clone", "runs")
	writeRuns(t, runs, map[string]string{"code-1": "", "code-2": "waldo-code-1-r0003-merge-0123456789ab", "other": ""}, []string{"code-1", "code-2"}, nil)
	joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "other"),
		plan: Plan{Name: "other", Store: "file://" + store}}
	gone := []string{
		"store/code-1/bob/waldo-code-1-r0003-merge-0123456789ab", // code-2 started from it
		"home/models/waldo-code-1-r0003-merge-0123456789ab",
		"store/code-2/bob/waldo-code-2-r0002-merge-0123456789ab",
		"store/code-2/bob/waldo-code-2-r0003-go-bob",
		"home/work/code-2/exports/waldo-code-2-r0003-go-alice",
	}
	kept := []string{
		"store/code-2/bob/waldo-code-2-r0003-merge-0123456789ab",
		"store/code-2/carol/waldo-code-2-r0003-merge-0123456789ab",
		"home/models/waldo-code-2-r0003-merge-0123456789ab",
	}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
}

// A run with rounds left by its plan is still going, though its next round hasn't begun: one based on its latest
// merge, between that round's decision and the next one's first claim, leaves its rounds from the base on.
func TestPruneLeavesARunWithRoundsLeftInItsPlan(t *testing.T) {
	for name, rounds := range map[string]string{
		"rounds left":        "  rounds: {pretrain: 4}\n",
		"a gate on its last": "  rounds: {pretrain: 2}\n  gates:\n    - {after: pretrain, heldout_loss_at_most: 1, extra_rounds: 2}\n",
		// pretrain rounds 0-1, its gate failing once makes round 2 a third, and posttrain's round 3 is still to come
		"a gate on an earlier stage": "  rounds: {pretrain: 1, posttrain: 1}\n  gates:\n    - {after: pretrain, heldout_loss_at_most: 1, extra_rounds: 2}\n",
	} {
		home, store := t.TempDir(), t.TempDir()
		runs := filepath.Join(home, "clone", "runs")
		writeRuns(t, runs, map[string]string{"code-2": "waldo-code-1-r0001-merge-0123456789ab"}, nil, nil)
		if err := os.MkdirAll(filepath.Join(runs, "code-1"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(runs, "code-1", RunFile), []byte("join:\n  name: code-1\n  base:\n    model: waldo-code-0-r0003-merge\n"+rounds), 0o644); err != nil {
			t.Fatal(err)
		}
		joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "code-2"),
			plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0001-merge-0123456789ab"}}}
		gone := []string{"store/code-1/bob/waldo-code-1-r0000-merge-0123456789ab"}
		kept := []string{"store/code-1/bob/waldo-code-1-r0001-go-bob", "home/work/code-1/exports/waldo-code-1-r0001-go-alice"}
		at := pruneFixture(t, home, store, gone, kept)

		joiner.prune(State{Rounds: []Round{{}}})

		t.Run(name, func(t *testing.T) { checkPruned(t, at, gone, kept) })
	}
}

// A gate on a stage with no rounds adds none, as Schedule skips it: a run whose last round is the base has no rounds
// left, and its work goes.
func TestPruneCountsNoRoundsForAGateOnAStageWithout(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	runs := filepath.Join(home, "clone", "runs")
	writeRuns(t, runs, map[string]string{"code-2": "waldo-code-1-r0001-merge-0123456789ab"}, nil, nil)
	if err := os.MkdirAll(filepath.Join(runs, "code-1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runs, "code-1", RunFile), []byte("join:\n  name: code-1\n  base:\n    model: waldo-code-0-r0003-merge\n"+
		"  rounds: {pretrain: 2}\n  gates:\n    - {after: posttrain, heldout_loss_at_most: 1, extra_rounds: 3}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: "waldo-code-1-r0001-merge-0123456789ab"}}}
	gone := []string{"store/code-1/bob/waldo-code-1-r0001-go-bob", "home/work/code-1/exports/waldo-code-1-r0001-go-alice"}
	kept := []string{"store/code-1/bob/waldo-code-1-r0001-merge-0123456789ab"}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
}

// A base is a merge as close names it, with its hash. The run it came from went on a round past it, then ended: before
// this run's round 0 is agreed, the base stays, in the models and in the store its URL names, and the rest goes.
func TestPruneKeepsTheBaseOfARunThatWentOnAndEnded(t *testing.T) {
	home, store := t.TempDir(), t.TempDir()
	runs := filepath.Join(home, "clone", "runs")
	base := "waldo-code-1-r0003-merge-0123456789ab"
	writeRuns(t, runs, map[string]string{"code-1": "", "code-2": base}, []string{"code-1"}, nil)
	joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, "code-2"),
		plan: Plan{Name: "code-2", Store: "file://" + store, Base: &PlanBase{Model: base}}}
	gone := []string{"store/code-1/bob/waldo-code-1-r0004-merge-aaaaaaaaaaaa", "home/models/waldo-code-1-r0004-merge-aaaaaaaaaaaa-fedcba987654"}
	kept := []string{"store/code-1/bob/" + base, "home/models/" + base + "-fedcba987654"}
	at := pruneFixture(t, home, store, gone, kept)

	joiner.prune(State{Rounds: []Round{{}}})

	checkPruned(t, at, gone, kept)
}

// A run named before run names were checked, code-r0002, keeps its models, whose names read like code's round 2: when
// code has ended, and when code itself prunes its rounds before 5.
func TestPruneKeepsTheModelsOfARunWhoseNameReadsLikeARound(t *testing.T) {
	decided := State{}
	for range 6 {
		decided.Rounds = append(decided.Rounds, Round{Merge: &MergeRecord{}})
	}
	for name, test := range map[string]struct {
		run   string
		ended []string
		state State
	}{"beside an ended run": {"other", []string{"code"}, State{Rounds: []Round{{}}}}, "in the run's own rounds": {"code", nil, decided}} {
		home, store := t.TempDir(), t.TempDir()
		runs := filepath.Join(home, "clone", "runs")
		writeRuns(t, runs, map[string]string{"code": "", "code-r0002": "", "other": ""}, test.ended, nil)
		joiner := &Joiner{Home: home, Identity: "alice", Log: &bytes.Buffer{}, runDir: filepath.Join(runs, test.run),
			plan: Plan{Name: test.run, Store: "file://" + store}}
		gone := []string{"home/models/waldo-code-r0001-go-alice"}
		kept := []string{"home/models/waldo-code-r0002-r0005-merge-0123456789ab", "home/models/waldo-code-r0002-r0006-go-alice"}
		at := pruneFixture(t, home, store, gone, kept)

		joiner.prune(test.state)

		t.Run(name, func(t *testing.T) { checkPruned(t, at, gone, kept) })
	}
}
