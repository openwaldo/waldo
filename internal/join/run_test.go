// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package join

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model"
	waldotokenizer "github.com/openwaldo/waldo/internal/tokenizer"
	"gopkg.in/yaml.v3"
)

// runCompose is a run file's training: one pre-training and one fine-tuning stage.
const runCompose = `kind: waldo-model-compose
schema: 1
interaction:
  template: user-assistant-v1
architecture:
  family: decoder-transformer
  context_tokens: 512
  vocabulary_size: 259
  hidden_size: 32
  intermediate_size: 64
  layers: 1
  attention_heads: 2
  key_value_heads: 1
  tie_embeddings: true
  parameter_dtype: bfloat16
  tokenizer: {name: byte, revision: builtin-byte-schema-1}
stages:
  - name: python
    type: pre-training
    objective: causal-language-modeling
    filter:
      main_content: true
    corpora:
      - path: code/permissive
        weight: 1
    parameters:
      profile: causal-pretrain-weighted
      steps: 2000                  # a single-model baseline's budget; join sets each unit's
      batch_size: 32
      sequence_length: 512
      learning_rate: 0.0006
      evaluation_selection: lowest-sha256-v1
  - name: sft
    type: fine-tuning
    objective: assistant-response-modeling
    conversation: {template: user-assistant-v1, supervised_roles: [assistant]}
    corpora:
      - path: post-train/sft/python-basics-v4
    parameters:
      profile: causal-pretrain-shuffled
      epochs: 8
      batch_size: 8
      sequence_length: 512
      learning_rate: 0.0005
`

const runJoin = `join:
  name: run
  units:
    u1: [pallets/flask, httpie/cli]
    u0: [TheAlgorithms/Python]
  replicas: 2
  closers: 2
  store: file:///tmp/store
  identities:
    alice: ssh-ed25519 AAAA
    bob: {key: ssh-ed25519 BBBB, hf: bob}
  rounds: {bootstrap_tokens: 2000000, pretrain: 2, tokens_per_round: 8192000, posttrain: 3, epochs_per_round: 8}
  replica_floor: 0.01
`

func writeRun(t *testing.T, text string) string {
	t.Helper()
	directory := t.TempDir()
	path := filepath.Join(directory, RunFile)
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestLoadRunReadsTheJoinBlock(t *testing.T) {
	plan, err := LoadRun(writeRun(t, runCompose+runJoin))
	if err != nil {
		t.Fatal(err)
	}
	// Units in sorted order, which is the order fine-tuning units take their slices in.
	if strings.Join(plan.Units, ",") != "u0,u1" || len(plan.UnitData["u1"]) != 2 || plan.Identities["bob"].HuggingFace != "bob" {
		t.Fatalf("plan = %+v", plan)
	}
	if got := strings.Join(plan.stages(), ","); got != "bootstrap,pretrain,pretrain,posttrain,posttrain,posttrain" {
		t.Fatalf("stages = %s", got)
	}
	if plan.Floor() != 0.01 || plan.Closers != 2 || plan.ClaimMinutes != 60 {
		t.Fatalf("plan = %+v", plan)
	}
	if steps, err := plan.pretrainSteps(); err != nil || steps != 500 {
		t.Fatalf("pretrain steps = %d, %v", steps, err)
	}
	// The same file is an ordinary compose, so it trains a single-model baseline too.
	compose, _, err := model.LoadCompose(writeRun(t, runCompose+runJoin))
	if err != nil || len(compose.Stages) != 2 {
		t.Fatalf("compose = %+v, %v", compose, err)
	}
}

func TestLoadRunRefusesWhatJoinCannotRun(t *testing.T) {
	for name, text := range map[string]string{
		"no join":         runCompose,
		"unknown key":     runCompose + runJoin + "  tamper: {round: 1}\n",
		"store":           runCompose + strings.Replace(runJoin, "file:///tmp/store", "s3://bucket", 1),
		"unit name":       runCompose + strings.Replace(runJoin, "u0: [", "../u0: [", 1),
		"all unit":        runCompose + strings.Replace(runJoin, "u0: [", "all: [", 1),
		"no epochs":       runCompose + strings.Replace(runJoin, ", epochs_per_round: 8", "", 1),
		"no bootstrap":    runCompose + strings.Replace(runJoin, "bootstrap_tokens: 2000000, ", "", 1),
		"no fine-tuning":  strings.SplitN(runCompose, "  - name: sft", 2)[0] + runJoin,
		"invalid compose": strings.Replace(runCompose, "schema: 1", "schema: 9", 1) + runJoin,
		"long names":      runCompose + strings.Replace(runJoin, "name: run", "name: python-code-assistant", 1),
		"round in name":   runCompose + strings.Replace(runJoin, "name: run", "name: a-r0000-b", 1), // its models would read as run a's
		"round at end":    runCompose + strings.Replace(runJoin, "name: run", "name: a-r0000", 1),
	} {
		if _, err := LoadRun(writeRun(t, text)); err == nil {
			t.Fatalf("%s: run accepted", name)
		}
	}
}

func TestLoadRunValidatesFiniteJoinControls(t *testing.T) {
	base := strings.Replace(runJoin, "  replica_floor: 0.01\n", "", 1)
	invalid := map[string]string{
		"claim NaN":          "  claim_minutes: .nan\n",
		"claim infinity":     "  claim_minutes: .inf\n",
		"claim negative":     "  claim_minutes: -1\n",
		"tolerance NaN":      "  replica_tolerance: .nan\n",
		"tolerance infinity": "  replica_tolerance: .inf\n",
		"tolerance negative": "  replica_tolerance: -1\n",
		"floor NaN":          "  replica_floor: .nan\n",
		"floor infinity":     "  replica_floor: .inf\n",
		"floor negative":     "  replica_floor: -1\n",
		"loss NaN":           "  gates:\n    - {after: pretrain, heldout_loss_at_most: .nan}\n",
		"loss infinity":      "  gates:\n    - {after: pretrain, heldout_loss_at_most: .inf}\n",
		"loss negative":      "  gates:\n    - {after: pretrain, heldout_loss_at_most: -1}\n",
		"unit loss negative": "  gates:\n    - {after: pretrain, heldout_loss_at_most: {u0: 1, u1: -1}}\n",
		"unit loss NaN":      "  gates:\n    - {after: pretrain, heldout_loss_at_most: {u0: .nan}}\n",
		"unknown unit":       "  gates:\n    - {after: pretrain, heldout_loss_at_most: {u0: 1, u9: 1}}\n",
		"no units":           "  gates:\n    - {after: pretrain, heldout_loss_at_most: {}}\n",
		"loss list":          "  gates:\n    - {after: pretrain, heldout_loss_at_most: [1, 2]}\n",
	}
	for name, control := range invalid {
		t.Run(name, func(t *testing.T) {
			if _, err := LoadRun(writeRun(t, runCompose+base+control)); err == nil {
				t.Fatal("run accepted")
			}
		})
	}

	plan, err := LoadRun(writeRun(t, runCompose+base+
		"  claim_minutes: 0\n"+
		"  replica_tolerance: 0\n"+
		"  replica_floor: 0\n"+
		"  gates:\n    - {after: pretrain, heldout_loss_at_most: 0}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if plan.ClaimMinutes != 60 || plan.Tolerance() != 0 || plan.Floor() != 0 || plan.Gates[0].HeldoutLossAtMost == nil || plan.Gates[0].HeldoutLossAtMost.Mean == nil || *plan.Gates[0].HeldoutLossAtMost.Mean != 0 {
		t.Fatalf("plan = %+v", plan)
	}
}

func TestAGateCanHoldEachUnitToItsOwnLoss(t *testing.T) {
	plan, err := LoadRun(writeRun(t, runCompose+runJoin+"  gates:\n    - after: pretrain\n      heldout_loss_at_most:\n        u0: 1.5\n        u1: 2\n"))
	if err != nil {
		t.Fatal(err)
	}
	limit := plan.Gates[0].HeldoutLossAtMost
	for name, test := range map[string]struct {
		losses map[string]float64
		passed bool
	}{
		"each under its own": {map[string]float64{"u0": 1.4, "u1": 1.9}, true},
		"at the limit":       {map[string]float64{"u0": 1.5, "u1": 2}, true},
		"one over":           {map[string]float64{"u0": 1.6, "u1": 0.1}, false}, // its mean, 0.85, would pass
		"other one over":     {map[string]float64{"u0": 0.1, "u1": 2.1}, false},
	} {
		if mean, passed := limit.passed(test.losses); passed != test.passed || mean != (test.losses["u0"]+test.losses["u1"])/2 {
			t.Fatalf("%s: mean %v passed %t, want passed %t", name, mean, passed, test.passed)
		}
	}
	// A single number still holds the units' mean to it.
	plan, err = LoadRun(writeRun(t, runCompose+runJoin+"  gates:\n    - {after: pretrain, heldout_loss_at_most: 1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if mean, passed := plan.Gates[0].HeldoutLossAtMost.passed(map[string]float64{"u0": 1.6, "u1": 0.2}); mean != 0.9 || !passed {
		t.Fatalf("mean gate: mean %v passed %t", mean, passed)
	}
}

// A plan's merge names DiLoCo's outer step, which a closer's compose takes from the round's base.
func TestAPlanCanMergeWithTheOuterStep(t *testing.T) {
	plan, err := LoadRun(writeRun(t, runCompose+runJoin+"  merge: {method: diloco-nesterov-f32-v1, momentum: 0.9, learning_rate: 0.7}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if plan.Merge == nil || *plan.Merge != (PlanMerge{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7}) {
		t.Fatalf("merge = %+v", plan.Merge)
	}
	across, err := LoadRun(writeRun(t, runCompose+runJoin+"  merge: {method: diloco-nesterov-f32-v1, momentum: 0.9, learning_rate: 0.7, across_segments: true}\n"))
	if err != nil || across.Merge == nil || !across.Merge.AcrossSegments {
		t.Fatalf("across_segments: %+v, %v", across.Merge, err)
	}
	accepted := []Submission{{Unit: "u0", Model: "run-r1-u0-alice", ModelSHA256: strings.Repeat("a", 64), Tokens: 3}, {Unit: "u1", Model: "run-r1-u1-bob", ModelSHA256: strings.Repeat("b", 64), Tokens: 5}}
	for previous, carry := range map[string]bool{"": false, "run-r0-merge": false, "run-r1-merge": true} {
		text, err := plan.mergeCompose(accepted, previous, carry)
		if err != nil {
			t.Fatal(err)
		}
		var compose model.Compose
		if err := yaml.Unmarshal([]byte(text), &compose); err != nil {
			t.Fatalf("%v\n%s", err, text)
		}
		if err := compose.Validate(); err != nil || len(compose.Base.Merge) != 2 || compose.Base.Merge[1] != (model.ComposeMergeParent{Model: published("run-r1-u1-bob", strings.Repeat("b", 64)), Weight: 5}) {
			t.Fatalf("%v\n%s", err, text)
		}
		want := &model.ComposeOuter{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7, Previous: previous, CarryMomentum: carry}
		if previous == "" {
			want = nil
		}
		if !reflect.DeepEqual(compose.Base.Outer, want) {
			t.Fatalf("outer = %+v\n%s", compose.Base.Outer, text)
		}
	}
	for name, merge := range map[string]string{
		"another method":   "{method: adam, momentum: 0.9, learning_rate: 0.7}",
		"momentum 1":       "{method: diloco-nesterov-f32-v1, momentum: 1, learning_rate: 0.7}",
		"no learning rate": "{method: diloco-nesterov-f32-v1, momentum: 0.9}",
		"learning rate 3":  "{method: diloco-nesterov-f32-v1, momentum: 0.9, learning_rate: 3}",
	} {
		if _, err := LoadRun(writeRun(t, runCompose+runJoin+"  merge: "+merge+"\n")); err == nil || !strings.Contains(err.Error(), "merge") {
			t.Fatalf("%s: %v", name, err)
		}
	}
}

// A round's outer step goes from its base, and carries the base's momentum within a segment, and across segments only
// when the plan's merge says so (across_segments): otherwise a segment's round 0
// starts from the last segment's merge, whose momentum belongs to that segment's rounds.
func TestTheOuterStepCarriesMomentumWithinASegmentAndAcrossOnlyWhenAsked(t *testing.T) {
	step := &PlanMerge{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7}
	across := &PlanMerge{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7, AcrossSegments: true}
	sha := strings.Repeat("c", 64)
	stepped := &MergeRecord{Model: "run-r0-merge", ModelSHA256: sha, Files: map[string]string{model.MomentumFile: strings.Repeat("d", 64)}}
	copied := &MergeRecord{Model: "run-r0-merge", ModelSHA256: sha, Files: map[string]string{"model.safetensors": sha}}
	for _, test := range []struct {
		name     string
		merge    *PlanMerge
		round    int
		base     *MergeRecord
		previous string
		carry    bool
	}{
		{"the plain mean", nil, 1, stepped, "", false},
		{"the bootstrap", step, 0, nil, "", false},
		{"a segment's first round, from the last segment's stepped merge", step, 0, stepped, published("run-r0-merge", sha), false},
		{"a later round, from a stepped merge", step, 1, stepped, published("run-r0-merge", sha), true},
		{"a later round, from a round of one unit, copied", step, 1, copied, published("run-r0-merge", sha), false},
		{"across segments, a segment's first round from a stepped merge", across, 0, stepped, published("run-r0-merge", sha), true},
		{"across segments, a segment's first round from a plain merge", across, 0, copied, published("run-r0-merge", sha), false},
		{"across segments, the bootstrap", across, 0, nil, "", false},
	} {
		previous, carry := Plan{Merge: test.merge}.outerFrom(test.round, test.base)
		if previous != test.previous || carry != test.carry {
			t.Errorf("%s: previous %q, carry %t", test.name, previous, carry)
		}
	}
}

// The closer has scored the merge on each unit's held-out records already; the gate reads those, not waldo again.
func TestAGateReadsTheMergesLossesTheCloserScored(t *testing.T) {
	plan, err := LoadRun(writeRun(t, runCompose+runJoin+"  gates:\n    - {after: pretrain, heldout_loss_at_most: 1}\n"))
	if err != nil {
		t.Fatal(err)
	}
	joiner := &Joiner{Waldo: filepath.Join(t.TempDir(), "no-waldo"), Log: &bytes.Buffer{}, plan: plan}

	result, err := joiner.checkGate(context.Background(), plan.Gates[0], Action{Stage: "pretrain"}, "merge", t.TempDir(), map[string]float64{"u0": 0.5, "u1": 1.25})

	if err != nil {
		t.Fatal(err)
	}
	if !result.Passed || *result.Value != 0.875 || result.Units["u1"] != 1.25 {
		t.Fatalf("gate %+v, value %v", result, *result.Value)
	}
}

// unitStage decodes the one stage of a unit's compose.
func unitStage(t *testing.T, plan Plan, stage, unit, base string) (model.Compose, model.Stage) {
	t.Helper()
	budget, err := plan.budget(stage)
	if err != nil {
		t.Fatal(err)
	}
	text, err := plan.unitCompose(stage, unit, base, 7, budget)
	if err != nil {
		t.Fatal(err)
	}
	var compose model.Compose
	if err := yaml.Unmarshal([]byte(text), &compose); err != nil {
		t.Fatalf("%v\n%s", err, text)
	}
	if len(compose.Stages) != 1 || compose.Join != nil || compose.Stages[0].Parameters.Seed != 7 {
		t.Fatalf("%s compose:\n%s", stage, text)
	}
	return compose, compose.Stages[0]
}

func TestUnitComposesCutTheRunFile(t *testing.T) {
	plan, err := LoadRun(writeRun(t, runCompose+runJoin))
	if err != nil {
		t.Fatal(err)
	}
	// The bootstrap trains every unit's sources from random weights for its tokens.
	compose, stage := unitStage(t, plan, "bootstrap", "all", "")
	if compose.Base != nil || stage.Type != "pre-training" || stage.Parameters.Tokens != 2000000 ||
		strings.Join(stage.Filter.Sources.Include, ",") != "TheAlgorithms/Python,pallets/flask,httpie/cli" {
		t.Fatalf("bootstrap = %+v, %+v", compose.Base, stage)
	}
	// A pretraining unit trains its own sources from the round's base for fixed steps; the stage's own filter stands.
	compose, stage = unitStage(t, plan, "pretrain", "u1", "round-base")
	if compose.Base == nil || compose.Base.Model != "round-base" || stage.Parameters.Steps != 500 ||
		strings.Join(stage.Filter.Sources.Include, ",") != "pallets/flask,httpie/cli" || stage.Filter.MainContent == nil || !*stage.Filter.MainContent ||
		stage.Parameters.EvaluationSelection != "lowest-sha256-v1" {
		t.Fatalf("pretrain = %+v, %+v", compose.Base, stage)
	}
	// A post-training unit trains its slice of the fine-tuning corpus for its epochs.
	compose, stage = unitStage(t, plan, "posttrain", "u1", "round-base")
	selection := stage.Corpora[0]
	if stage.Type != "fine-tuning" || stage.Parameters.Epochs != 8 || selection.Filter == nil || selection.Filter.Slice == nil ||
		selection.Filter.Slice.Index == nil || *selection.Filter.Slice.Index != 1 || selection.Filter.Slice.Count != 2 || compose.Interaction.Template != "user-assistant-v1" {
		t.Fatalf("posttrain = %+v", stage)
	}
	if interaction, err := plan.interaction(); err != nil || !strings.Contains(interaction, "template: user-assistant-v1") {
		t.Fatalf("interaction = %q, %v", interaction, err)
	}
	if plan.vocabulary() != 259 {
		t.Fatalf("vocabulary = %d", plan.vocabulary())
	}
	budget, err := plan.budget("pretrain")
	if err != nil {
		t.Fatal(err)
	}
	cut := func(unit string, seed int, budget Budget) string {
		text, err := plan.unitCompose("pretrain", unit, "round-base", seed, budget)
		if err != nil {
			t.Fatal(err)
		}
		return text
	}
	line := func(text, key string) string {
		for _, line := range strings.Split(text, "\n") {
			if strings.HasPrefix(strings.TrimSpace(line), key+":") {
				return strings.TrimSpace(line)
			}
		}
		return ""
	}
	// Rounds shuffle differently but hold out the same records; units hold out their own.
	roundOne, roundTwo, other := cut("u1", pieceSeed(plan.Name, 1, "u1"), budget), cut("u1", pieceSeed(plan.Name, 2, "u1"), budget), cut("u0", 7, budget)
	if line(roundOne, "seed") == line(roundTwo, "seed") || line(roundOne, "evaluation_seed") != line(roundTwo, "evaluation_seed") ||
		line(roundOne, "evaluation_seed") == line(other, "evaluation_seed") {
		t.Fatalf("seeds: %q %q, %q %q, %q", line(roundOne, "seed"), line(roundTwo, "seed"), line(roundOne, "evaluation_seed"), line(roundTwo, "evaluation_seed"), line(other, "evaluation_seed"))
	}
	// Units publish their last weights; the closers' probe only evaluates, on the same records.
	probe := cut("u1", pieceSeed(plan.Name, 1, "u1"), probeBudget)
	if line(roundOne, "artifact_selection") != "artifact_selection: final" || line(probe, "artifact_selection") != "" ||
		line(probe, "evaluation_seed") != line(roundOne, "evaluation_seed") {
		t.Fatalf("unit:\n%s\nprobe:\n%s", roundOne, probe)
	}
}

func TestUnitsInheritATrainedTokenizerFromTheirBase(t *testing.T) {
	trained := strings.Replace(runCompose, "  tokenizer: {name: byte, revision: builtin-byte-schema-1}\n", `  tokenizer:
    training:
      algorithm: byte-bpe-v1
      sample_bytes: 4194304
      seed: 1
      distribution_policy: distributable
      corpora:
        - path: code/permissive
`, 1)
	trained = strings.Replace(trained, "vocabulary_size: 259", "vocabulary_size: 1024", 1)
	plan, err := LoadRun(writeRun(t, trained+runJoin))
	if err != nil {
		t.Fatal(err)
	}
	// The bootstrap trains the tokenizer from the run file's declaration.
	compose, _ := unitStage(t, plan, "bootstrap", "all", "")
	if compose.Architecture.Tokenizer.Training == nil {
		t.Fatalf("bootstrap architecture = %+v", compose.Architecture)
	}
	// Later units declare no architecture, so they take the base's, trained tokenizer included.
	for _, stage := range []string{"pretrain", "posttrain"} {
		if compose, _ := unitStage(t, plan, stage, "u1", "round-base"); compose.Architecture != (model.Architecture{}) {
			t.Fatalf("%s architecture = %+v", stage, compose.Architecture)
		}
	}
	// So do a byte-tokenizer run's, so a declared initialization or dropout, which a pulled base doesn't record, never mismatches.
	plan, err = LoadRun(writeRun(t, strings.Replace(runCompose, "vocabulary_size: 259", "vocabulary_size: 259\n  dropout: 0.1", 1)+runJoin))
	if err != nil {
		t.Fatal(err)
	}
	if compose, _ := unitStage(t, plan, "pretrain", "u1", "round-base"); compose.Architecture != (model.Architecture{}) {
		t.Fatalf("byte architecture = %+v", compose.Architecture)
	}
}

func TestATokenizerFileBesideTheRunFileTravelsWithIt(t *testing.T) {
	artifact, err := waldotokenizer.TrainByteBPE([]waldotokenizer.Sample{{ID: "one", Text: "small deterministic tokenizer sample"}}, 300, 1024, strings.Repeat("a", 64))
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(artifact)
	if err != nil {
		t.Fatal(err)
	}
	pinned := strings.Replace(runCompose, "  tokenizer: {name: byte, revision: builtin-byte-schema-1}\n", "  tokenizer: {artifact_path: tokenizer.json}\n", 1)
	pinned = strings.Replace(pinned, "vocabulary_size: 259", fmt.Sprintf("vocabulary_size: %d", artifact.VocabularySize), 1)
	directory := t.TempDir()
	path := filepath.Join(directory, RunFile)
	for file, data := range map[string][]byte{RunFile: []byte(pinned + runJoin), "tokenizer.json": encoded} {
		if err := os.WriteFile(filepath.Join(directory, file), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	plan, err := LoadRun(path)
	if err != nil {
		t.Fatal(err)
	}
	// The bootstrap's compose is written under the joiner's work directory, not beside the run file, and still finds it.
	budget, err := plan.budget("bootstrap")
	if err != nil {
		t.Fatal(err)
	}
	text, err := plan.unitCompose("bootstrap", "all", "", 7, budget)
	if err != nil {
		t.Fatal(err)
	}
	elsewhere := filepath.Join(t.TempDir(), "composes", "bootstrap.yaml")
	if err := os.MkdirAll(filepath.Dir(elsewhere), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(elsewhere, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	compose, _, err := model.LoadCompose(elsewhere)
	if err != nil {
		t.Fatalf("%v\n%s", err, text)
	}
	if compose.Architecture.Tokenizer.Artifact == nil || compose.Architecture.Tokenizer.Revision != artifact.Revision {
		t.Fatalf("bootstrap tokenizer = %+v", compose.Architecture.Tokenizer)
	}
	// The run's pin covers it: another tokenizer is another run.
	before, err := Pin(directory, plan)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(directory, "tokenizer.json"), append(encoded, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
	if after, err := Pin(directory, plan); err != nil || after == before {
		t.Fatalf("an edited tokenizer kept the pin: %s, %v", after, err)
	}
	// A tokenizer outside the run directory couldn't be pinned, so a run file can't name one.
	outside := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(outside, encoded, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRun(writeRun(t, strings.Replace(pinned, "artifact_path: tokenizer.json", "artifact_path: "+outside, 1)+runJoin)); err == nil {
		t.Fatal("a tokenizer outside the run directory was accepted")
	}
	// Nor through a link, which each machine would follow to its own file.
	linked := t.TempDir()
	if err := os.WriteFile(filepath.Join(linked, RunFile), []byte(pinned+runJoin), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(linked, "tokenizer.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRun(filepath.Join(linked, RunFile)); err == nil {
		t.Fatal("a tokenizer linked from outside the run directory was accepted")
	}
	// Nor through a linked directory on its way.
	through := t.TempDir()
	if err := os.WriteFile(filepath.Join(through, RunFile), []byte(strings.Replace(pinned, "artifact_path: tokenizer.json", "artifact_path: sub/tokenizer.json", 1)+runJoin), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Dir(outside), filepath.Join(through, "sub")); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRun(filepath.Join(through, RunFile)); err == nil {
		t.Fatal("a tokenizer reached through a linked directory was accepted")
	}
}

func TestProbesDropScheduleLengths(t *testing.T) {
	scheduled := strings.Replace(runCompose, "      evaluation_selection: lowest-sha256-v1\n", "      evaluation_selection: lowest-sha256-v1\n      warmup_steps: 100\n      checkpoint_every: 500\n", 1)
	plan, err := LoadRun(writeRun(t, scheduled+runJoin))
	if err != nil {
		t.Fatal(err)
	}
	// A real unit keeps the run file's schedule; the one-step probe would fail validation with it.
	_, stage := unitStage(t, plan, "pretrain", "u1", "round-base")
	if stage.Parameters.WarmupSteps == nil || *stage.Parameters.WarmupSteps != 100 {
		t.Fatalf("unit parameters = %+v", stage.Parameters)
	}
	text, err := plan.unitCompose("pretrain", "u1", "", 7, probeBudget)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(text, "warmup_steps") || strings.Contains(text, "checkpoint_every") || !strings.Contains(text, "tokens: 16384") {
		t.Fatalf("probe compose:\n%s", text)
	}
}

func TestPinIsTheRunFile(t *testing.T) {
	path := writeRun(t, runCompose+runJoin)
	before, err := Pin(filepath.Dir(path), Plan{})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(strings.Replace(runCompose, "0.0006", "0.0007", 1)+runJoin), 0o644); err != nil {
		t.Fatal(err)
	}
	if after, err := Pin(filepath.Dir(path), Plan{}); err != nil || after == before {
		t.Fatalf("an edited training kept the pin: %s, %v", after, err)
	}
}

func TestPlanBaseStartsTheRun(t *testing.T) {
	digest := strings.Repeat("a", 64)
	base := "  base:\n    model: python-base\n    url: file:///srv/python-base\n    model_sha256: " + digest + "\n    files:\n      model.safetensors: " + digest + "\n"
	withBase := strings.Replace(runJoin, "bootstrap_tokens: 2000000, ", "", 1) + base
	plan, err := LoadRun(writeRun(t, runCompose+withBase))
	if err != nil {
		t.Fatal(err)
	}
	// No bootstrap: round 0 is the first pretraining round, from the base.
	if got := strings.Join(plan.stages(), ","); got != "pretrain,pretrain,posttrain,posttrain,posttrain" || plan.start().ModelSHA256 != digest {
		t.Fatalf("stages %s, start %+v", got, plan.start())
	}
	merge := MergeRecord{Kind: MergeKind, Schema: RecordSchema, Run: "run", Stage: "pretrain", Model: "m", ModelSHA256: strings.Repeat("c", 64),
		Files: map[string]string{"model.safetensors": strings.Repeat("c", 64)}, Accepted: []AcceptedUnit{{Unit: "u0", Model: "u"}}}
	if validMerge(merge, plan, 0, "pretrain", plan.start()) {
		t.Fatal("a round-0 merge that did not start from the base counted")
	}
	merge.BaseSHA256 = &digest
	if !validMerge(merge, plan, 0, "pretrain", plan.start()) {
		t.Fatal("a round-0 merge from the base did not count")
	}
	for name, bad := range map[string]string{
		"remote url":    strings.Replace(base, "file:///srv", "huggingface://someone", 1),
		"unpinned file": strings.Replace(base, "model.safetensors: "+digest, "model.safetensors: "+strings.Repeat("b", 64), 1),
		"bad name":      strings.Replace(base, "model: python-base", "model: ../x", 1),
	} {
		if _, err := LoadRun(writeRun(t, runCompose+strings.Replace(withBase, base, bad, 1))); err == nil {
			t.Fatalf("%s: base accepted", name)
		}
	}
}

func TestGatesBuildATrainingLadder(t *testing.T) {
	gates := "  gates:\n    - {after: pretrain, heldout_loss_at_most: 1.5, extra_rounds: 2}\n"
	plan, err := LoadRun(writeRun(t, runCompose+runJoin+gates))
	if err != nil {
		t.Fatal(err)
	}
	stages := func(slots []Slot) string {
		var names []string
		for _, slot := range slots {
			name := slot.Stage
			if slot.Gate != nil {
				name += "*"
			}
			names = append(names, name)
		}
		return strings.Join(names, ",")
	}
	merge := func(passed *bool) *MergeRecord {
		record := &MergeRecord{}
		if passed != nil {
			record.Gate = &GateResult{After: "pretrain", Passed: *passed}
		}
		return record
	}
	yes, no := true, false
	for name, test := range map[string]struct {
		decided []*MergeRecord
		want    string
		stopped bool
	}{
		// Until the gate round is decided, nothing after it is known.
		"planned":        {nil, "bootstrap,pretrain,pretrain*", false},
		"gate passes":    {[]*MergeRecord{merge(nil), merge(nil), merge(&yes)}, "bootstrap,pretrain,pretrain*,posttrain,posttrain,posttrain", false},
		"gate fails":     {[]*MergeRecord{merge(nil), merge(nil), merge(&no)}, "bootstrap,pretrain,pretrain*,pretrain*", false},
		"passes late":    {[]*MergeRecord{merge(nil), merge(nil), merge(&no), merge(&yes)}, "bootstrap,pretrain,pretrain*,pretrain*,posttrain,posttrain,posttrain", false},
		"never passes":   {[]*MergeRecord{merge(nil), merge(nil), merge(&no), merge(&no), merge(&no)}, "bootstrap,pretrain,pretrain*,pretrain*,pretrain*", true},
		"undecided gate": {[]*MergeRecord{merge(nil), merge(nil), nil}, "bootstrap,pretrain,pretrain*", false},
	} {
		slots, stopped := plan.Schedule(test.decided)
		if got := stages(slots); got != test.want || stopped != test.stopped {
			t.Fatalf("%s: schedule %s (stopped %t), want %s (stopped %t)", name, got, stopped, test.want, test.stopped)
		}
	}
	// A gate round's merges carry its result, and only gate rounds' do.
	gate := plan.gate("pretrain")
	if !gated(MergeRecord{Gate: &GateResult{After: "pretrain"}}, gate) || gated(MergeRecord{}, gate) || gated(MergeRecord{Gate: &GateResult{After: "pretrain"}}, nil) {
		t.Fatal("gate results do not follow gate rounds")
	}
	// Whether the gate passed is part of what closers must agree on.
	if (MergeRecord{Gate: &GateResult{After: "pretrain", Passed: true}}).decision() == (MergeRecord{Gate: &GateResult{After: "pretrain"}}).decision() {
		t.Fatal("a passed and a failed gate made the same decision")
	}
	for name, bad := range map[string]string{
		"two kinds":   "  gates:\n    - {after: pretrain, heldout_loss_at_most: 1.5, evaluation: e.json, evaluator: [python3, e.py]}\n",
		"no kind":     "  gates:\n    - {after: pretrain}\n",
		"bad stage":   "  gates:\n    - {after: bootstrap, heldout_loss_at_most: 1}\n",
		"twice":       "  gates:\n    - {after: pretrain, heldout_loss_at_most: 1}\n    - {after: pretrain, heldout_loss_at_most: 2}\n",
		"no runner":   "  gates:\n    - {after: posttrain, evaluation: e.json}\n",
		"escape path": "  gates:\n    - {after: posttrain, evaluation: ../e.json, evaluator: [python3, e.py]}\n",
	} {
		if _, err := LoadRun(writeRun(t, runCompose+runJoin+bad)); err == nil {
			t.Fatalf("%s: gate accepted", name)
		}
	}
}

func TestPinCoversTheGateFiles(t *testing.T) {
	gates := "  gates:\n    - {after: posttrain, evaluation: eval.json, evaluator: [python3, evaluate.py]}\n"
	path := writeRun(t, runCompose+runJoin+gates)
	directory := filepath.Dir(path)
	for _, file := range []string{"eval.json", "evaluate.py"} {
		if err := os.WriteFile(filepath.Join(directory, file), []byte(file), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	plan, err := LoadRun(path)
	if err != nil {
		t.Fatal(err)
	}
	before, err := Pin(directory, plan)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(directory, "evaluate.py"), []byte("changed"), 0o644); err != nil {
		t.Fatal(err)
	}
	if after, err := Pin(directory, plan); err != nil || after == before {
		t.Fatalf("an edited evaluator kept the pin: %s, %v", after, err)
	}
}

func TestTheE2EComposeIsARunFile(t *testing.T) {
	compose, err := os.ReadFile("../../testing/join/compose.yaml")
	if err != nil {
		t.Fatal(err)
	}
	join := strings.Replace(runJoin, "posttrain: 3, ", "posttrain: 0, ", 1)
	plan, err := LoadRun(writeRun(t, string(compose)+join))
	if err != nil {
		t.Fatal(err)
	}
	if _, stage := unitStage(t, plan, "pretrain", "u0", "base"); strings.Join(stage.Filter.Sources.Include, ",") != "TheAlgorithms/Python" {
		t.Fatalf("stage = %+v", stage)
	}
}

// A run file that inherits its architecture from a base still gives closers a probe compose that loads.
func TestProbesOfAnInheritedArchitectureLoad(t *testing.T) {
	digest := strings.Repeat("a", 64)
	start, end := strings.Index(runCompose, "architecture:"), strings.Index(runCompose, "stages:")
	inherited := runCompose[:start] + "base:\n  model: python-base\n" + runCompose[end:]
	base := "  base:\n    model: python-base\n    url: file:///srv/python-base\n    model_sha256: " + digest + "\n    files:\n      model.safetensors: " + digest + "\n"
	plan, err := LoadRun(writeRun(t, inherited+strings.Replace(runJoin, "bootstrap_tokens: 2000000, ", "", 1)+base))
	if err != nil {
		t.Fatal(err)
	}
	text, err := plan.unitCompose("pretrain", "u1", "waldo-run-r0001-u1-alice-0123456789ab", 7, probeBudget)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "probe.yaml")
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, _, err := model.LoadCompose(path); err != nil {
		t.Fatalf("probe compose: %v\n%s", err, text)
	}
}

// A gate's mean sums the units' losses in unit order, as every closer does, so a mean at the limit passes or fails the
// same way each time: 0.1 + 0.2 + 0.3 in that order is a hair above 0.6.
func TestAGatesMeanIsTheSameEveryTime(t *testing.T) {
	limit := 0.2
	for range 200 {
		if _, passed := (LossLimit{Mean: &limit}).passed(map[string]float64{"a": 0.1, "b": 0.2, "c": 0.3}); passed {
			t.Fatal("the gate passed a mean that unit order puts above its limit")
		}
	}
}

// A merge is named by what makes it: the units it merges and, when it steps from the base, the step. A plain merge's
// name is as it always was; an edited plan's other step is another merge, never one an earlier closer made.
func TestAMergeIsNamedByItsUnitsAndItsStep(t *testing.T) {
	accepted := []Submission{{Unit: "u0", ModelSHA256: strings.Repeat("a", 64)}, {Unit: "u1", ModelSHA256: strings.Repeat("b", 64)}}
	plain := sha256.Sum256([]byte("u0 " + strings.Repeat("a", 64) + "\nu1 " + strings.Repeat("b", 64) + "\n"))
	if got := (Plan{}).mergeDigest(accepted, "", false); got != hex.EncodeToString(plain[:])[:12] {
		t.Fatalf("a plain merge is named %s", got)
	}
	diloco := Plan{Merge: &PlanMerge{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7}}
	names := map[string]bool{(Plan{}).mergeDigest(accepted, "", false): true}
	for _, name := range []string{
		diloco.mergeDigest(accepted, "run-r1-merge", false),
		diloco.mergeDigest(accepted, "run-r1-merge", true),
		diloco.mergeDigest(accepted, "run-r2-merge", true),
		(Plan{Merge: &PlanMerge{Method: model.OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.5}}).mergeDigest(accepted, "run-r1-merge", true),
	} {
		if names[name] {
			t.Fatalf("two merges are named %s", name)
		}
		names[name] = true
	}
	if diloco.mergeDigest(accepted[:1], "run-r1-merge", true) != (Plan{}).mergeDigest(accepted[:1], "", false) {
		t.Fatal("a round of one unit, taken whole, is named by its step")
	}
}
