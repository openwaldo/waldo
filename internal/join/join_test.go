// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package join

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/training"
)

func signingKey(t *testing.T, name string) (string, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if output, err := exec.Command("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", path).CombinedOutput(); err != nil {
		t.Fatalf("ssh-keygen: %v: %s", err, output)
	}
	public, err := os.ReadFile(path + ".pub")
	if err != nil {
		t.Fatal(err)
	}
	return path, strings.Join(strings.Fields(string(public))[:2], " ")
}

// testRun is the run file runDirectory writes, which fixtures pin.
const testRun = "kind: waldo-model-compose\n"

// testPlanSHA256 is the Pin of a run directory holding testRun.
var testPlanSHA256 = func() string {
	digest := sha256.Sum256([]byte(testRun))
	manifest := sha256.Sum256([]byte(RunFile + " " + hex.EncodeToString(digest[:]) + "\n"))
	return hex.EncodeToString(manifest[:])
}()

// runDirectory is a run directory holding the run file fixtures pin.
func runDirectory(t *testing.T) string {
	t.Helper()
	directory := t.TempDir()
	if err := os.WriteFile(filepath.Join(directory, RunFile), []byte(testRun), 0o644); err != nil {
		t.Fatal(err)
	}
	return directory
}

func submissionFixture(unit, identity string) Submission {
	digest := strings.Repeat("a", 64)
	return Submission{
		Kind: SubmissionKind, Schema: RecordSchema, Run: "run", Round: 0, Stage: "bootstrap", Unit: unit, Identity: identity,
		Model: "waldo-run-r0000-" + unit + "-" + identity, ModelSHA256: digest,
		Files: map[string]string{"model.safetensors": digest, "config.json": strings.Repeat("b", 64)}, Plan: testPlanSHA256,
	}
}

func claimFixture(slot string, attempt int, identity string) Claim {
	return Claim{Kind: ClaimKind, Schema: RecordSchema, Run: "run", Round: 0, Stage: "bootstrap", Slot: slot, Attempt: attempt, Identity: identity, CreatedAt: "2026-10-21T10:00:00+00:00", Plan: testPlanSHA256}
}

func mergeFixture(identity, digest string) MergeRecord {
	return MergeRecord{Kind: MergeKind, Schema: RecordSchema, Run: "run", Round: 0, Stage: "bootstrap", Identity: identity, Method: "single",
		Accepted: []AcceptedUnit{{Unit: "all", Identity: "alice", Model: "waldo-run-r0000-all-alice", ModelSHA256: strings.Repeat("a", 64)}},
		Model:    "waldo-run-r0000-merge", ModelSHA256: digest, Files: map[string]string{"model.safetensors": digest}, ClosedAt: "2026-10-21T11:00:00+00:00", Plan: testPlanSHA256}
}

// signer writes signed records into one round of a run directory.
func signer(t *testing.T, runDir string) func(string, any, string) {
	return func(file string, record any, key string) {
		t.Helper()
		if err := writeSigned(filepath.Join(roundDir(runDir, 0), file), record, key); err != nil {
			t.Fatal(err)
		}
	}
}

func TestReadStateVerifiesSignatures(t *testing.T) {
	aliceKey, alicePublic := signingKey(t, "alice")
	malloryKey, _ := signingKey(t, "mallory")
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 2, Closers: 1, Identities: map[string]Identity{"alice": {Key: alicePublic}, "bob": {Key: alicePublic}}}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), aliceKey)
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), aliceKey)
	// Forged: claims bob but signed by another key. Misplaced: a valid record in the wrong file.
	write("claims/all-2.yaml", claimFixture("all-2", 1, "bob"), malloryKey)
	write("submissions/all-bob.yaml", submissionFixture("all", "bob"), malloryKey)
	write("submissions/u9-alice.yaml", submissionFixture("all", "alice"), aliceKey)
	state, err := ReadState(runDir, plan, allowed)
	if err != nil {
		t.Fatal(err)
	}
	if got := state.Rounds[0].Submissions["all"]; len(got) != 1 || got[0].Identity != "alice" || len(state.Rounds[0].Claims) != 1 {
		t.Fatalf("round = %+v", state.Rounds[0])
	}
	// A forged merge is no merge: it never closes the round.
	write("claims/close-1.yaml", claimFixture("close-1", 1, "bob"), malloryKey)
	write("merges/bob.yaml", mergeFixture("bob", strings.Repeat("c", 64)), malloryKey)
	if state, err = ReadState(runDir, plan, allowed); err != nil || state.Rounds[0].Merge != nil || len(state.Rounds[0].Merges) != 0 {
		t.Fatalf("forged merge counted: %+v, %v", state.Rounds[0], err)
	}
}

func TestReadStateCountsOnlyClaimedWork(t *testing.T) {
	key, public := signingKey(t, "alice")
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 2, Closers: 1, Identities: map[string]Identity{"alice": {Key: public}}}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), key)
	write("merges/alice.yaml", mergeFixture("alice", strings.Repeat("c", 64)), key)
	// Out of place: a second attempt with no first, and a slot beyond the plan's replicas.
	write("claims/all-1.2.yaml", claimFixture("all-1", 2, "alice"), key)
	write("claims/all-3.yaml", claimFixture("all-3", 1, "alice"), key)
	write("claims/all-2.yaml", claimFixture("all-1", 1, "alice"), key)
	state, err := ReadState(runDir, plan, allowed)
	if err != nil {
		t.Fatal(err)
	}
	if round := state.Rounds[0]; len(round.Claims) != 0 || len(round.Submissions) != 0 || len(round.Merges) != 0 {
		t.Fatalf("unclaimed work counted: %+v", round)
	}
	// One identity holds one replica slot of a unit, however many it claims.
	for _, file := range []string{"all-1.2.yaml", "all-2.yaml"} {
		if err := os.Remove(filepath.Join(roundDir(runDir, 0), "claims", file)); err != nil {
			t.Fatal(err)
		}
	}
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), key)
	write("claims/all-2.yaml", claimFixture("all-2", 1, "alice"), key)
	if state, err = ReadState(runDir, plan, allowed); err != nil {
		t.Fatal(err)
	}
	if round := state.Rounds[0]; len(round.Claims) != 1 || len(round.Claims["all-1"]) != 1 || len(round.Submissions["all"]) != 1 || len(round.replicas("all", 2)) != 1 {
		t.Fatalf("round = %+v", round)
	}
}

func TestReadStateIgnoresMalformedRecords(t *testing.T) {
	key, public := signingKey(t, "bob")
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Identities: map[string]Identity{"bob": {Key: public}}}
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*Submission){
		"model path":     func(record *Submission) { record.Model = "../../.." },
		"file path":      func(record *Submission) { record.Files["../../.bashrc"] = strings.Repeat("d", 64) },
		"hidden file":    func(record *Submission) { record.Files[".git"] = strings.Repeat("d", 64) },
		"other run":      func(record *Submission) { record.Run = "another-run" },
		"wrong kind":     func(record *Submission) { record.Kind = MergeKind },
		"wrong stage":    func(record *Submission) { record.Stage = "pretrain" },
		"unpinned file":  func(record *Submission) { record.Files["model.safetensors"] = strings.Repeat("e", 64) },
		"other plan":     func(record *Submission) { record.Plan = strings.Repeat("f", 64) },
		"another's name": func(record *Submission) { record.Model = "waldo-run-r0000-all-alice" },
	} {
		runDir := runDirectory(t)
		record := submissionFixture("all", "bob")
		mutate(&record)
		write := signer(t, runDir)
		write("claims/all-1.yaml", claimFixture("all-1", 1, "bob"), key)
		write("submissions/all-bob.yaml", record, key)
		state, err := ReadState(runDir, plan, allowed)
		if err != nil {
			t.Fatal(err)
		}
		if len(state.Rounds[0].Submissions) != 0 {
			t.Fatalf("%s: malformed record accepted: %+v", name, state.Rounds[0].Submissions)
		}
	}
}

func TestMajorityOfClosersDecidesRound(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob", "carol", "dave"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 3, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	honest, cheat := strings.Repeat("c", 64), strings.Repeat("f", 64)
	for position, name := range []string{"alice", "bob", "carol"} {
		write("claims/close-"+strconv.Itoa(position+1)+".yaml", claimFixture("close-"+strconv.Itoa(position+1), 1, name), keys[name])
	}
	read := func() Round {
		t.Helper()
		state, err := ReadState(runDir, plan, allowed)
		if err != nil {
			t.Fatal(err)
		}
		return state.Rounds[0]
	}
	now := time.Date(2026, 10, 21, 10, 30, 0, 0, time.UTC)
	// One honest merge and one cheat: no majority yet, and the third closer's slot is still held.
	write("merges/alice.yaml", mergeFixture("alice", honest), keys["alice"])
	write("merges/bob.yaml", mergeFixture("bob", cheat), keys["bob"])
	if round := read(); round.Merge != nil || len(round.Merges) != 2 {
		t.Fatalf("round decided without a majority: %+v", round)
	}
	if got := stateOf(plan, []Round{read()}).Next("dave", now); got.Kind != "idle" {
		t.Fatalf("dave = %+v, want idle while close-3 is held", got)
	}
	// A fourth closer claimed before the vote split does not count.
	early := claimFixture("close-4", 1, "dave")
	early.CreatedAt = "2026-10-21T10:30:00+00:00"
	write("claims/close-4.yaml", early, keys["dave"])
	write("merges/dave.yaml", mergeFixture("dave", honest), keys["dave"])
	if round := read(); round.Merge != nil || len(round.Votes) != 2 {
		t.Fatalf("an early fourth closer counted: %+v", round.Votes)
	}
	for _, file := range []string{"claims/close-4.yaml", "claims/close-4.yaml.sig", "merges/dave.yaml", "merges/dave.yaml.sig"} {
		if err := os.Remove(filepath.Join(roundDir(runDir, 0), file)); err != nil {
			t.Fatal(err)
		}
	}
	// The third closer splits the vote three ways, which opens a fourth slot.
	write("merges/carol.yaml", mergeFixture("carol", strings.Repeat("e", 64)), keys["carol"])
	if got := stateOf(plan, []Round{read()}).Next("dave", now); got.Kind != "claim" || got.Slot != "close-4" {
		t.Fatalf("dave = %+v, want a claim on close-4", got)
	}
	late := claimFixture("close-4", 1, "dave")
	late.CreatedAt = "2026-10-21T11:05:00+00:00"
	write("claims/close-4.yaml", late, keys["dave"])
	write("merges/dave.yaml", mergeFixture("dave", honest), keys["dave"])
	round := read()
	if round.Merge == nil || round.Merge.ModelSHA256 != honest {
		t.Fatalf("merge = %+v, want the honest majority", round.Merge)
	}
	agreeing, dissenting := round.Agreeing()
	if len(agreeing) != 2 || len(dissenting) != 2 {
		t.Fatalf("agreeing %d, dissenting %d", len(agreeing), len(dissenting))
	}
}

// stateOf is a run's state from rounds built by hand, scheduled as ReadState schedules them.
func stateOf(plan Plan, rounds []Round) State {
	var decided []*MergeRecord
	for _, round := range rounds {
		decided = append(decided, round.Merge)
	}
	slots, _ := plan.Schedule(decided)
	return State{Plan: plan, Rounds: rounds, Slots: slots}
}

func TestNextAction(t *testing.T) {
	plan := Plan{Units: []string{"u0", "u1"}, Replicas: 2, Closers: 1, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}}
	merged := Round{Merge: &MergeRecord{}}
	// round builds a round from "slot identity" claims, "unit identity" submissions, and "merge identity" merges.
	round := func(entries ...string) Round {
		result := Round{Claims: map[string][]Claim{}, Latest: map[string]Attempt{}, Submissions: map[string][]Submission{}, Merged: map[string]bool{}}
		for _, entry := range entries {
			kind, rest, _ := strings.Cut(entry, ":")
			first, identity, _ := strings.Cut(rest, " ")
			switch kind {
			case "claim", "late":
				created := "2026-10-21T10:10:00+00:00"
				if kind == "late" {
					created = "2026-10-21T09:00:00+00:00"
				}
				attempt := len(result.Claims[first]) + 1
				result.Claims[first] = append(result.Claims[first], Claim{Slot: first, Attempt: attempt, Identity: identity, CreatedAt: created})
				result.Latest[first] = Attempt{Number: attempt, CreatedAt: created}
			case "submit":
				result.Submissions[first] = append(result.Submissions[first], Submission{Unit: first, Identity: identity})
			case "merge":
				result.Merges = append(result.Merges, MergeRecord{Identity: identity})
				result.Merged[identity] = true
			}
		}
		return result
	}
	// slot is identity's first free slot of unit, in its own order of positions.
	slot := func(identity, unit string, number, count int, taken ...int) string {
		for _, position := range positions(identity, number, count) {
			if !slices.Contains(taken, position) {
				return fmt.Sprintf("%s-%d", unit, position)
			}
		}
		return ""
	}
	full := []string{"claim:all-1 alice", "claim:all-2 bob", "submit:all alice", "submit:all bob"}
	now := time.Date(2026, 10, 21, 10, 30, 0, 0, time.UTC)
	for name, test := range map[string]struct {
		rounds   []Round
		identity string
		want     Action
	}{
		"claims first slot": {nil, "alice", Action{Kind: "claim", Round: 0, Stage: "bootstrap", Unit: "all", Slot: slot("alice", "all", 0, 2), Attempt: 1}},
		"claims next slot":  {[]Round{round("claim:all-1 alice")}, "bob", Action{Kind: "claim", Round: 0, Stage: "bootstrap", Unit: "all", Slot: "all-2", Attempt: 1}},
		"trains its claim":  {[]Round{round("claim:all-1 alice")}, "alice", Action{Kind: "contribute", Round: 0, Stage: "bootstrap", Unit: "all"}},
		"slots all held":    {[]Round{round("claim:all-1 alice", "claim:all-2 bob")}, "carol", Action{Kind: "idle", Round: 0, Stage: "bootstrap"}},
		"retakes expired":   {[]Round{round("claim:all-1 alice", "late:all-2 bob")}, "carol", Action{Kind: "claim", Round: 0, Stage: "bootstrap", Unit: "all", Slot: "all-2", Attempt: 2}},
		"waits on others":   {[]Round{round("claim:all-1 alice", "claim:all-2 bob", "submit:all alice")}, "alice", Action{Kind: "idle", Round: 0, Stage: "bootstrap"}},
		"claims close":      {[]Round{round(full...)}, "carol", Action{Kind: "claim", Round: 0, Stage: "bootstrap", Unit: "close", Slot: slot("carol", "close", 0, 1), Attempt: 1}},
		"closes its claim":  {[]Round{round(append(full, "claim:close-1 carol")...)}, "carol", Action{Kind: "close", Round: 0, Stage: "bootstrap", Unit: "close"}},
		"waits on closer":   {[]Round{round(append(full, "claim:close-1 carol")...)}, "alice", Action{Kind: "idle", Round: 0, Stage: "bootstrap"}},
		"lowest free unit":  {[]Round{merged, round("claim:u0-1 alice", "claim:u0-2 bob")}, "carol", Action{Kind: "claim", Round: 1, Stage: "pretrain", Unit: "u1", Slot: slot("carol", "u1", 1, 2), Attempt: 1}},
		"other units open":  {[]Round{merged, round("claim:u0-1 alice", "claim:u0-2 bob", "submit:u0 alice", "submit:u0 bob")}, "alice", Action{Kind: "claim", Round: 1, Stage: "pretrain", Unit: "u1", Slot: slot("alice", "u1", 1, 2), Attempt: 1}},
		"done":              {[]Round{merged, merged}, "alice", Action{Kind: "done", Round: 1}},
	} {
		if got := stateOf(plan, test.rounds).Next(test.identity, now); got != test.want {
			t.Fatalf("%s: next = %+v, want %+v", name, got, test.want)
		}
	}
}

func TestComposeInputsAreDeterministic(t *testing.T) {
	// Every replica of a unit must train, and every verifier probe, with the same seed.
	if got := pieceSeed("mixed-v1", 0, "all"); got != 7855955 {
		t.Fatalf("pieceSeed = %d", got)
	}
	if got := pieceSeed("python-basics-v1", 7, "u2"); got != 15339753 {
		t.Fatalf("pieceSeed = %d", got)
	}
}

func TestScreenSetsAsideOnlyBadReplicas(t *testing.T) {
	start := strings.Repeat("0", 64)
	base := &MergeRecord{ModelSHA256: start}
	replica := func(identity, weights string, tokens int64, from string) Submission {
		return Submission{Unit: "u0", Identity: identity, ModelSHA256: strings.Repeat(weights, 64), Tokens: tokens, BaseSHA256: &from}
	}
	stale := strings.Repeat("9", 64)
	for name, test := range map[string]struct {
		records []Submission
		kept    []string
	}{
		"honest":       {[]Submission{replica("a", "1", 100, start), replica("b", "2", 100, start), replica("c", "3", 100, start)}, []string{"a", "b", "c"}},
		"stale base":   {[]Submission{replica("a", "1", 100, start), replica("b", "2", 100, stale), replica("c", "3", 100, start)}, []string{"a", "c"}},
		"identical":    {[]Submission{replica("a", "1", 100, start), replica("b", "1", 100, start), replica("c", "3", 100, start)}, []string{"a", "b", "c"}},
		"odd tokens":   {[]Submission{replica("a", "1", 100, start), replica("b", "2", 999, start), replica("c", "3", 100, start)}, []string{"a", "c"}},
		"split tokens": {[]Submission{replica("a", "1", 100, start), replica("b", "2", 999, start)}, nil},
	} {
		kept, refused := screen(test.records, base)
		var names []string
		for _, record := range kept {
			names = append(names, record.Identity)
		}
		if strings.Join(names, ",") != strings.Join(test.kept, ",") || len(kept)+len(refused) != len(test.records) {
			t.Fatalf("%s: kept %v, refused %+v", name, names, refused)
		}
	}
}

func TestDecidedRoundStaysDecided(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob", "mallory", "trent"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 3, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	honest, other := strings.Repeat("c", 64), strings.Repeat("f", 64)
	write("claims/close-1.yaml", claimFixture("close-1", 1, "alice"), keys["alice"])
	write("claims/close-2.yaml", claimFixture("close-2", 1, "bob"), keys["bob"])
	write("merges/alice.yaml", mergeFixture("alice", honest), keys["alice"])
	write("merges/bob.yaml", mergeFixture("bob", honest), keys["bob"])
	// Two identities share close-3 by attempts and sign another merge with no clock: one slot is one vote.
	write("claims/close-3.yaml", claimFixture("close-3", 1, "mallory"), keys["mallory"])
	write("claims/close-3.2.yaml", claimFixture("close-3", 2, "trent"), keys["trent"])
	for _, name := range []string{"mallory", "trent"} {
		record := mergeFixture(name, other)
		record.ClosedAt = ""
		write("merges/"+name+".yaml", record, keys[name])
	}
	state, err := ReadState(runDir, plan, allowed)
	if err != nil {
		t.Fatal(err)
	}
	if round := state.Rounds[0]; round.Merge == nil || round.Merge.ModelSHA256 != honest || len(round.Votes) != 3 {
		t.Fatalf("decision = %+v, votes %d", round.Merge, len(round.Votes))
	}
	// A merge that does not start from the decided round is no vote in the next.
	next := mergeFixture("alice", other)
	next.Round, next.Stage = 1, "pretrain"
	next.Accepted[0].Unit = "u0"
	next.BaseSHA256 = &honest
	if !validMerge(next, plan, 1, "pretrain", state.Rounds[0].Merge) {
		t.Fatal("a merge from the decided base did not count")
	}
	wrong := strings.Repeat("e", 64)
	next.BaseSHA256 = &wrong
	if validMerge(next, plan, 1, "pretrain", state.Rounds[0].Merge) {
		t.Fatal("a merge from the wrong base counted")
	}
}

func TestBudgetsSetAsideShortRuns(t *testing.T) {
	joiner := &Joiner{}
	run := func(steps int64) model.RunBOM {
		var bom model.RunBOM
		bom.Parameters.Steps = steps
		return bom
	}
	present := []Submission{{Identity: "a"}, {Identity: "b"}, {Identity: "c"}}
	exports := []string{"a", "b", "c"}
	_, kept, _, refused := joiner.budgets("bootstrap", "all", exports, present, []model.RunBOM{run(250), run(1), run(250)}, nil)
	if len(kept) != 2 || kept[0].Identity != "a" || kept[1].Identity != "c" || len(refused) != 1 || refused[0].Identities[0] != "b" {
		t.Fatalf("kept %+v, refused %+v", kept, refused)
	}
}

func TestRoundsStopAtTheRoundBoundary(t *testing.T) {
	joiner := &Joiner{Rounds: 2}
	// Started while round 3 is open: rounds 3 and 4 are its to work in, idle or not.
	for _, action := range []Action{{Kind: "idle", Round: 3}, {Kind: "contribute", Round: 3}, {Kind: "close", Round: 4}} {
		if joiner.stops(action) {
			t.Fatalf("stopped at %+v", action)
		}
	}
	if !joiner.stops(Action{Kind: "claim", Round: 5}) {
		t.Fatal("claimed work in round 5 after two rounds")
	}
	// A finished run reports done rather than stopping, and no limit never stops.
	if joiner.stops(Action{Kind: "done", Round: 9}) || (&Joiner{}).stops(Action{Kind: "claim", Round: 99}) {
		t.Fatal("stopped a done run or one without a limit")
	}
}

func TestOnlyACheckpointPastTheFirstStepIsKept(t *testing.T) {
	progress := func(steps ...int64) *training.Progress {
		var kept training.Progress
		for _, step := range steps {
			kept.Checkpoints = append(kept.Checkpoints, training.Checkpoint{Step: step})
		}
		return &kept
	}
	for name, test := range map[string]struct {
		runs []model.RunRecord
		want int64
	}{
		"interrupted after saves": {[]model.RunRecord{{State: model.RunInterrupted, Progress: progress(1, 150, 300)}}, 300},
		"only the first step":     {[]model.RunRecord{{State: model.RunInterrupted, Progress: progress(1)}}, 1},
		"failed outright":         {[]model.RunRecord{{State: model.RunFailed, Progress: progress(1, 150)}}, 0},
		"never started":           {[]model.RunRecord{{State: model.RunPlanned}}, 0},
	} {
		if got := savedStep(model.Inspection{Runs: test.runs}); got != test.want {
			t.Errorf("%s: saved step %d, want %d", name, got, test.want)
		}
	}
}

// A closer whose claim expired, landing its merge after the slot's next holder voted and the round was decided, does not undo the decision.
func TestLateMergeFromAnExpiredClaimKeepsTheDecision(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob", "carol", "dave"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 3, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	read := func() Round {
		t.Helper()
		state, err := ReadState(runDir, plan, allowed)
		if err != nil {
			t.Fatal(err)
		}
		return state.Rounds[0]
	}
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	write("claims/close-1.yaml", claimFixture("close-1", 1, "alice"), keys["alice"])
	write("claims/close-2.yaml", claimFixture("close-2", 1, "bob"), keys["bob"])
	write("claims/close-3.yaml", claimFixture("close-3", 1, "carol"), keys["carol"])
	// Alice's close outlives claim_minutes, and dave retakes close-1.
	later := time.Date(2026, 10, 21, 11, 30, 0, 0, time.UTC)
	if got := stateOf(plan, []Round{read()}).Next("dave", later); got.Kind != "claim" || got.Slot != "close-1" || got.Attempt != 2 {
		t.Fatalf("dave = %+v, want a retake of close-1", got)
	}
	retake := claimFixture("close-1", 2, "dave")
	retake.CreatedAt = "2026-10-21T11:30:00+00:00"
	write("claims/close-1.2.yaml", retake, keys["dave"])
	honest, other := strings.Repeat("c", 64), strings.Repeat("f", 64)
	write("merges/dave.yaml", mergeFixture("dave", honest), keys["dave"])
	write("merges/bob.yaml", mergeFixture("bob", honest), keys["bob"])
	if round := read(); round.Merge == nil || round.Merge.ModelSHA256 != honest {
		t.Fatalf("round not decided by dave and bob: %+v", round.Merge)
	}
	write("merges/alice.yaml", mergeFixture("alice", other), keys["alice"])
	if round := read(); round.Merge == nil || round.Merge.ModelSHA256 != honest {
		t.Fatalf("a late merge changed the decided round: %+v", round.Merge)
	}
}

// A retake stands down once the slot's holder has landed its merge, so it never takes that holder's vote.
func TestRetakeAfterTheHolderMergedStandsDown(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob", "carol", "dave"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 3, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	write("claims/close-1.yaml", claimFixture("close-1", 1, "alice"), keys["alice"])
	// Dave saw close-1 expired and retook it; whether he must stand down depends on alice's merge.
	retake := claimFixture("close-1", 2, "dave")
	retake.CreatedAt = "2026-10-21T11:30:00+00:00"
	write("claims/close-1.2.yaml", retake, keys["dave"])
	displaces := func() bool {
		t.Helper()
		state, err := ReadState(runDir, plan, allowed)
		if err != nil {
			t.Fatal(err)
		}
		return state.displaces(0, "close-1.2.yaml")
	}
	if displaces() {
		t.Fatal("a retake of an expired claim with no merge stood down")
	}
	write("merges/alice.yaml", mergeFixture("alice", strings.Repeat("c", 64)), keys["alice"])
	if !displaces() {
		t.Fatal("a retake landing after the holder's merge would take its vote")
	}
}

// A majority of the plan's closers decides the round whichever of their slots they took.
func TestClosersDecideWhicheverSlotsTheyHold(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob", "carol"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 3, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	honest := strings.Repeat("c", 64)
	for _, slot := range []struct{ position, identity string }{{"2", "alice"}, {"3", "bob"}} {
		write("claims/close-"+slot.position+".yaml", claimFixture("close-"+slot.position, 1, slot.identity), keys[slot.identity])
		write("merges/"+slot.identity+".yaml", mergeFixture(slot.identity, honest), keys[slot.identity])
	}
	state, err := ReadState(runDir, plan, allowed)
	if err != nil {
		t.Fatal(err)
	}
	if merge := state.Rounds[0].Merge; merge == nil || merge.ModelSHA256 != honest {
		t.Fatalf("two of three closers agreed, with close-1 unclaimed, and the round is undecided: %+v", merge)
	}
}

// The configuration and tokenizer the next round imports are part of what closers agree on.
func TestDecisionCoversTheFilesTheNextRoundImports(t *testing.T) {
	record := mergeFixture("alice", strings.Repeat("c", 64))
	other := mergeFixture("bob", strings.Repeat("c", 64))
	other.Files["config.json"] = strings.Repeat("2", 64)
	if record.decision() == other.decision() {
		t.Fatal("merges with different config.json agree")
	}
	other.Files = maps.Clone(record.Files)
	other.Files[model.MomentumFile] = strings.Repeat("4", 64) // the next round's outer step carries it
	if record.decision() == other.decision() {
		t.Fatal("merges with different momentum agree")
	}
	other.Files = maps.Clone(record.Files)
	other.Files["EU-BOM.json"] = strings.Repeat("3", 64) // release metadata carries each closer's own timestamps
	if record.decision() != other.decision() {
		t.Fatal("merges that differ only in release metadata disagree")
	}
}

// Closers who keep the runs repository in different places write the same round record.
func TestRoundRecordIsTheSameForEveryCloser(t *testing.T) {
	accepted := []Submission{submissionFixture("all", "alice")}
	var digests []string
	for range 2 {
		clone := t.TempDir()
		runDir := filepath.Join(clone, "runs", "run")
		path := filepath.Join(roundDir(runDir, 0), "submissions", "all-alice.yaml")
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("{}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		joiner := &Joiner{clone: clone, runDir: runDir, plan: Plan{Name: "run"}, planSHA256: testPlanSHA256}
		target := t.TempDir()
		if err := joiner.writeRound(target, Action{Round: 0, Stage: "bootstrap"}, nil, "single", accepted); err != nil {
			t.Fatal(err)
		}
		digest, err := hashFile(filepath.Join(target, model.RoundFile))
		if err != nil {
			t.Fatal(err)
		}
		digests = append(digests, digest)
	}
	if digests[0] != digests[1] {
		t.Fatal("closers' round records differ with where they keep the runs repository")
	}
}

// A claim committed but never pushed, as by a pass killed before its push, loses to another identity's
// claim on the same slot, and the next pass carries on rather than failing every sync.
func TestSyncRecoversFromAnUnpushedClaimThatLostItsSlot(t *testing.T) {
	work := t.TempDir()
	run := func(directory string, args ...string) {
		t.Helper()
		command := exec.Command("git", args...)
		command.Dir = directory
		command.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, output)
		}
	}
	run(work, "init", "-q", "--bare", "-b", "main", "runs.git")
	run(work, "clone", "-q", "runs.git", "seed")
	if err := os.WriteFile(filepath.Join(work, "seed", "README"), []byte("runs\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	run(filepath.Join(work, "seed"), "add", "README")
	run(filepath.Join(work, "seed"), "commit", "-q", "-m", "seed")
	run(filepath.Join(work, "seed"), "push", "-q", "origin", "main")
	claim := func(clone, identity string) {
		run(work, "clone", "-q", "runs.git", clone)
		directory := filepath.Join(work, clone, "runs", "r", "claims")
		if err := os.MkdirAll(directory, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(directory, "u0-1.yaml"), []byte(identity+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		run(filepath.Join(work, clone), "add", ".")
		run(filepath.Join(work, clone), "commit", "-q", "-m", "claim by "+identity)
	}
	claim("bob", "bob")
	claim("carol", "carol")
	run(filepath.Join(work, "carol"), "push", "-q")
	joiner := &Joiner{clone: filepath.Join(work, "bob"), run: "runs/r"}
	for pass := range 2 {
		if err := joiner.sync(t.Context()); err != nil {
			t.Fatalf("pass %d: %v", pass+1, err)
		}
	}
	if data, err := os.ReadFile(filepath.Join(work, "bob", "runs", "r", "claims", "u0-1.yaml")); err != nil || string(data) != "carol\n" {
		t.Fatalf("bob's clone holds %q, %v; carol's claim stands", data, err)
	}
}

func TestPushReplaysARecordWithoutAGitIdentityOfTheMachines(t *testing.T) {
	work := t.TempDir()
	global := filepath.Join(work, "gitconfig")
	if err := os.WriteFile(global, []byte("[user]\n\tuseConfigOnly = true\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GIT_CONFIG_GLOBAL", global)
	t.Setenv("GIT_CONFIG_NOSYSTEM", "1")
	run := func(directory string, args ...string) {
		t.Helper()
		command := exec.Command("git", append([]string{"-c", "user.name=t", "-c", "user.email=t@t"}, args...)...)
		command.Dir = directory
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, output)
		}
	}
	run(work, "init", "-q", "--bare", "-b", "main", "runs.git")
	run(work, "clone", "-q", "runs.git", "seed")
	run(filepath.Join(work, "seed"), "commit", "-q", "--allow-empty", "-m", "seed")
	run(filepath.Join(work, "seed"), "push", "-q", "origin", "main")
	for _, identity := range []string{"bob", "carol"} {
		run(work, "clone", "-q", "runs.git", identity)
		if err := os.WriteFile(filepath.Join(work, identity, identity+".yaml"), []byte(identity+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		run(filepath.Join(work, identity), "add", ".")
		run(filepath.Join(work, identity), "commit", "-q", "-m", "record by "+identity)
	}
	run(filepath.Join(work, "carol"), "push", "-q")
	joiner := &Joiner{clone: filepath.Join(work, "bob"), run: "runs/r", Identity: "bob", Email: "bob@example.com"}
	if won, err := joiner.push(t.Context()); !won || err != nil {
		t.Fatalf("push = %v, %v; bob's record must land on top of carol's", won, err)
	}
}

// After an edit to the run file, closers whose merges were signed under the old one can close again.
func TestEditedRunLetsEarlierClosersCloseAgain(t *testing.T) {
	keys, identities := map[string]string{}, map[string]Identity{}
	for _, name := range []string{"alice", "bob"} {
		key, public := signingKey(t, name)
		keys[name], identities[name] = key, Identity{Key: public}
	}
	plan := Plan{Name: "run", Units: []string{"u0"}, Replicas: 1, Closers: 1, ClaimMinutes: 60, Rounds: RoundsPlan{Pretrain: 1}, Identities: identities}
	runDir := runDirectory(t)
	allowed := filepath.Join(t.TempDir(), "allowed_signers")
	if err := writeAllowedSigners(allowed, plan.Identities); err != nil {
		t.Fatal(err)
	}
	write := signer(t, runDir)
	// Under the earlier run file, alice and bob each closed round 0.
	for _, name := range []string{"alice", "bob"} {
		old := mergeFixture(name, strings.Repeat("c", 64))
		old.Plan = strings.Repeat("9", 64)
		write("merges/"+name+".yaml", old, keys[name])
	}
	// Under the edited one, alice trained round 0 again.
	write("claims/all-1.yaml", claimFixture("all-1", 1, "alice"), keys["alice"])
	write("submissions/all-alice.yaml", submissionFixture("all", "alice"), keys["alice"])
	state, err := ReadState(runDir, plan, allowed)
	if err != nil {
		t.Fatal(err)
	}
	if len(state.Rounds[0].Merges) != 0 {
		t.Fatal("fixture: old-plan merges counted")
	}
	now := time.Date(2026, 10, 21, 10, 30, 0, 0, time.UTC)
	for _, name := range []string{"alice", "bob"} {
		if got := state.Next(name, now); got.Kind != "claim" {
			t.Fatalf("%s = %+v under the edited run, want a claim on a closing slot; nobody can ever close round 0", name, got)
		}
	}
}

// A merge re-closed with a rewritten JOIN-ROUND.json is published again, so its URL serves what its record pins.
func TestRepublishedMergeServesWhatItsRecordPins(t *testing.T) {
	store := t.TempDir()
	joiner := &Joiner{Identity: "alice", Log: io.Discard, plan: Plan{Name: "run", Store: "file://" + store}}
	export := filepath.Join(t.TempDir(), "waldo-run-r0000-merge-abc")
	if err := os.MkdirAll(export, 0o755); err != nil {
		t.Fatal(err)
	}
	write := func(round string) {
		if err := os.WriteFile(filepath.Join(export, "JOIN-ROUND.json"), []byte(round), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"plan_sha256":"old"}`)
	if _, err := joiner.publish(context.Background(), export); err != nil {
		t.Fatal(err)
	}
	write(`{"plan_sha256":"new"}`)
	url, err := joiner.publish(context.Background(), export)
	if err != nil {
		t.Fatal(err)
	}
	pinned, _ := fileHashes(export)
	files := map[string]string{"JOIN-ROUND.json": pinned["JOIN-ROUND.json"]}
	target := filepath.Join(t.TempDir(), "fetched")
	if err := (model.Puller{}).FetchPinned(context.Background(), url, files, target); err != nil {
		t.Fatalf("the record's own URL fails its pins: %v", err)
	}
}

// An expired earlier holder's late submission does not change which replica a full round's slot holds.
func TestLateSubmissionKeepsTheJudgedReplicaSet(t *testing.T) {
	round := Round{Claims: map[string][]Claim{"u0-1": {
		{Slot: "u0-1", Attempt: 1, Identity: "alice", CreatedAt: "2026-10-21T09:00:00+00:00"},
		{Slot: "u0-1", Attempt: 2, Identity: "bob", CreatedAt: "2026-10-21T10:10:00+00:00"},
	}}, Submissions: map[string][]Submission{"u0": {{Unit: "u0", Identity: "bob"}}}}
	before := round.replicas("u0", 1)
	round.Submissions["u0"] = append(round.Submissions["u0"], Submission{Unit: "u0", Identity: "alice"})
	after := round.replicas("u0", 1)
	if before[0].Identity != after[0].Identity {
		t.Fatalf("the full round judged %s's replica; after alice's late submission closers judge %s's", before[0].Identity, after[0].Identity)
	}
}

// A unit's export is trained weights, which carry neither a merge's link to its round nor an outer step's momentum. A
// submission pinning either is refused: in a round of one unit, the merge would be its files as they are, and the next
// round's outer step would carry a momentum no step left.
func TestASubmissionPinningAMergesFilesOrTwoNamesForOneFileIsRefused(t *testing.T) {
	plan := Plan{Name: "run", Units: []string{"all"}}
	if !validSubmission(submissionFixture("all", "alice"), plan, 0, "bootstrap") {
		t.Fatal("the fixture is refused")
	}
	// In any case: a case-insensitive filesystem, as the Macs', takes Momentum.safetensors for momentum.safetensors,
	// and Config.json beside config.json for one file, so its closers would refuse what Linux closers accept.
	for _, file := range []string{model.MomentumFile, model.RoundFile, "Momentum.safetensors", "join-round.json", "Config.json", "Model.safetensors"} {
		submission := submissionFixture("all", "mallory")
		submission.Files[file] = strings.Repeat("c", 64)
		if validSubmission(submission, plan, 0, "bootstrap") {
			t.Errorf("a submission pinning %s is accepted", file)
		}
	}
}

// Only a claim's path is one two honest identities both write. A conflict anywhere else, a file outside the records
// or another identity's junk at this one's own submission path, lost no slot: the unpushed record stays, and the
// pass says why it can't go on.
func TestSyncKeepsARecordWhenTheConflictIsntAClaim(t *testing.T) {
	for _, path := range []string{"README", "runs/r/rounds/round-0000/submissions/u0-bob.yaml"} {
		t.Run(path, func(t *testing.T) {
			work := t.TempDir()
			run := func(directory string, args ...string) {
				t.Helper()
				command := exec.Command("git", args...)
				command.Dir = directory
				command.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
				if output, err := command.CombinedOutput(); err != nil {
					t.Fatalf("git %v: %v: %s", args, err, output)
				}
			}
			write := func(path, text string) {
				t.Helper()
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			run(work, "init", "-q", "--bare", "-b", "main", "runs.git")
			run(work, "clone", "-q", "runs.git", "seed")
			run(filepath.Join(work, "seed"), "commit", "-q", "--allow-empty", "-m", "seed")
			run(filepath.Join(work, "seed"), "push", "-q", "origin", "main")
			for _, identity := range []string{"bob", "carol"} {
				run(work, "clone", "-q", "runs.git", identity)
				write(filepath.Join(work, identity, path), identity+"\n")
				run(filepath.Join(work, identity), "add", ".")
				run(filepath.Join(work, identity), "commit", "-q", "-m", "by "+identity)
			}
			run(filepath.Join(work, "carol"), "push", "-q")
			joiner := &Joiner{clone: filepath.Join(work, "bob"), run: "runs/r"}

			err := joiner.sync(t.Context())

			if err == nil || !strings.Contains(err.Error(), path) {
				t.Fatalf("sync = %v; it must say the conflict at %s stops it", err, path)
			}
			if data, err := os.ReadFile(filepath.Join(work, "bob", path)); err != nil || string(data) != "bob\n" {
				t.Fatalf("bob's clone holds %q, %v; his unpushed commit stays", data, err)
			}
		})
	}
}

// A clone serves every run of its repo. A cut-short pass of another run left a claim that lost its slot: this run's
// sync stands down and carries on, as that run's own would.
func TestSyncRecoversFromAnotherRunsClaimThatLostItsSlot(t *testing.T) {
	work := t.TempDir()
	run := func(directory string, args ...string) {
		t.Helper()
		command := exec.Command("git", args...)
		command.Dir = directory
		command.Env = append(os.Environ(), "GIT_AUTHOR_NAME=t", "GIT_AUTHOR_EMAIL=t@t", "GIT_COMMITTER_NAME=t", "GIT_COMMITTER_EMAIL=t@t")
		if output, err := command.CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v: %s", args, err, output)
		}
	}
	run(work, "init", "-q", "--bare", "-b", "main", "runs.git")
	run(work, "clone", "-q", "runs.git", "seed")
	run(filepath.Join(work, "seed"), "commit", "-q", "--allow-empty", "-m", "seed")
	run(filepath.Join(work, "seed"), "push", "-q", "origin", "main")
	for _, identity := range []string{"bob", "carol"} {
		run(work, "clone", "-q", "runs.git", identity)
		directory := filepath.Join(work, identity, "runs", "old run", "claims")
		if err := os.MkdirAll(directory, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(directory, "u0-1.yaml"), []byte(identity+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		run(filepath.Join(work, identity), "add", ".")
		run(filepath.Join(work, identity), "commit", "-q", "-m", "claim by "+identity)
	}
	run(filepath.Join(work, "carol"), "push", "-q")
	joiner := &Joiner{clone: filepath.Join(work, "bob"), run: "runs/r"}
	for pass := range 2 {
		if err := joiner.sync(t.Context()); err != nil {
			t.Fatalf("pass %d of runs/r: %v", pass+1, err)
		}
	}
	if data, err := os.ReadFile(filepath.Join(work, "bob", "runs", "old run", "claims", "u0-1.yaml")); err != nil || string(data) != "carol\n" {
		t.Fatalf("bob's clone holds %q, %v; carol's claim stands", data, err)
	}
}
