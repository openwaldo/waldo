// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

// Package join contributes to a training run kept in a git repository of signed records.
package join

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/modelweights"
	"gopkg.in/yaml.v3"
)

// RunFile is a run's one file: a WALDO compose with a join block.
const RunFile = "run.yaml"

// Plan is a run's join block; Compose is the run file each unit's work is cut from.
type Plan struct {
	Name             string              `yaml:"name"`
	UnitData         map[string][]string `yaml:"units"` // unit to the sources its pre-training stage reads
	Replicas         int                 `yaml:"replicas"`
	Closers          int                 `yaml:"closers"`
	ClaimMinutes     float64             `yaml:"claim_minutes"`
	Store            string              `yaml:"store"`
	Identities       map[string]Identity `yaml:"identities"`
	Base             *PlanBase           `yaml:"base"`
	Rounds           RoundsPlan          `yaml:"rounds"`
	MinStepsPerRound int                 `yaml:"min_steps_per_round"`
	ReplicaTolerance *float64            `yaml:"replica_tolerance"`
	ReplicaFloor     *float64            `yaml:"replica_floor"`
	Gates            []Gate              `yaml:"gates"`
	Merge            *PlanMerge          `yaml:"merge"` // a round's outer step; weighted-mean-f32-v1 when absent

	Units   []string   `yaml:"-"` // unit names in order; a fine-tuning unit takes the slice at its position
	Compose *yaml.Node `yaml:"-"` // the run file's compose mapping
	Dir     string     `yaml:"-"` // the run directory, which holds the files the run file names
}

// Gate is what a stage's last merge must meet, or the stage gets up to ExtraRounds more rounds.
type Gate struct {
	After             string     `yaml:"after"` // pretrain or posttrain
	HeldoutLossAtMost *LossLimit `yaml:"heldout_loss_at_most"`
	Evaluation        string     `yaml:"evaluation"` // evaluation BOM in the run directory
	Evaluator         []string   `yaml:"evaluator"`  // run in the run directory as: <command...> <model> <evaluation BOM> <results.json>
	ExtraRounds       int        `yaml:"extra_rounds"`
}

// LossLimit is a gate's held-out loss: one number the units' mean must reach, or a number per unit.
type LossLimit struct {
	Mean  *float64
	Units map[string]float64
}

func (limit *LossLimit) UnmarshalYAML(node *yaml.Node) error {
	switch node.Kind {
	case yaml.ScalarNode:
		return node.Decode(&limit.Mean)
	case yaml.MappingNode:
		return node.Decode(&limit.Units)
	}
	return fmt.Errorf("heldout_loss_at_most must be a number, or a number per unit")
}

// passed measures a merge's held-out losses by unit against the limit, and gives their mean too.
func (limit LossLimit) passed(losses map[string]float64) (float64, bool) {
	total := 0.0
	for _, unit := range slices.Sorted(maps.Keys(losses)) { // in unit order, so every closer's sum is the same
		total += losses[unit]
	}
	mean := total / float64(len(losses))
	if limit.Mean != nil {
		return mean, mean <= *limit.Mean
	}
	for unit, most := range limit.Units {
		if loss, scored := losses[unit]; !scored || loss > most {
			return mean, false
		}
	}
	return mean, true
}

func (limit LossLimit) valid(units []string) bool {
	if limit.Mean != nil {
		return finiteNonNegative(*limit.Mean)
	}
	for unit, most := range limit.Units {
		if !slices.Contains(units, unit) || !finiteNonNegative(most) {
			return false
		}
	}
	return len(limit.Units) > 0
}

type RoundsPlan struct {
	BootstrapTokens int64 `yaml:"bootstrap_tokens"`
	Pretrain        int   `yaml:"pretrain"`
	TokensPerRound  int64 `yaml:"tokens_per_round"` // each pretraining unit's budget, as fixed steps
	Posttrain       int   `yaml:"posttrain"`
	EpochsPerRound  int   `yaml:"epochs_per_round"` // each post-training unit's budget over its slice
}

// PlanMerge is the outer step a round's merge takes from the round's base: DiLoCo's, model.OuterMethodDiLoCo.
// AcrossSegments carries the momentum the base holds into a segment's first round, as into its later ones.
type PlanMerge struct {
	Method         string  `yaml:"method"`
	Momentum       float64 `yaml:"momentum"`
	LearningRate   float64 `yaml:"learning_rate"`
	AcrossSegments bool    `yaml:"across_segments"`
}

// PlanBase is a published package a run starts from instead of random weights.
type PlanBase struct {
	Model       string            `yaml:"model"`
	URL         string            `yaml:"url"`
	ModelSHA256 string            `yaml:"model_sha256"`
	Files       map[string]string `yaml:"files"`
}

// Identity is a plan contributor's ssh signing key. A bare string is just the key.
type Identity struct {
	Key         string `yaml:"key"`
	HuggingFace string `yaml:"hf"` // accepted from run files written for Hugging Face stores; unused
}

func (identity *Identity) UnmarshalYAML(node *yaml.Node) error {
	if node.Kind == yaml.ScalarNode {
		identity.Key = node.Value
		return nil
	}
	if node.Kind != yaml.MappingNode {
		return fmt.Errorf("identity must be a signing key or a {key, hf} mapping")
	}
	for index := 0; index < len(node.Content); index += 2 {
		if key := node.Content[index].Value; key != "key" && key != "hf" {
			return fmt.Errorf("identity has unknown field %q", key)
		}
	}
	type plain Identity
	return node.Decode((*plain)(identity))
}

// LoadRun reads a run file, a valid compose whose join block is decoded strictly.
func LoadRun(path string) (Plan, error) {
	if _, _, err := model.LoadCompose(path); err != nil {
		return Plan{}, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return Plan{}, err
	}
	var document yaml.Node
	if err := yaml.Unmarshal(data, &document); err != nil || len(document.Content) != 1 || document.Content[0].Kind != yaml.MappingNode {
		return Plan{}, fmt.Errorf("%s: a run file is a compose mapping", path)
	}
	compose := document.Content[0]
	block := mapGet(compose, "join")
	if block == nil {
		return Plan{}, fmt.Errorf("%s: a run file needs a join block", path)
	}
	encoded, err := yaml.Marshal(block)
	if err != nil {
		return Plan{}, err
	}
	var plan Plan
	decoder := yaml.NewDecoder(bytes.NewReader(encoded))
	decoder.KnownFields(true)
	if err := decoder.Decode(&plan); err != nil {
		return Plan{}, fmt.Errorf("%s: join: %w", path, err)
	}
	plan.Compose = compose
	if plan.Dir, err = filepath.Abs(filepath.Dir(path)); err != nil {
		return Plan{}, err
	}
	for unit := range plan.UnitData {
		plan.Units = append(plan.Units, unit)
	}
	sort.Strings(plan.Units)
	if err := plan.check(); err != nil {
		return Plan{}, fmt.Errorf("%s: %w", path, err)
	}
	return plan, nil
}

// holds is whether file is a regular file under the run directory, reached through no link, so every machine reads the
// same bytes and the pin covers them.
func (plan *Plan) holds(file string) bool {
	if filepath.IsAbs(file) || strings.Contains(file, "..") {
		return false
	}
	directory, err := filepath.EvalSymlinks(plan.Dir)
	if err != nil {
		return false
	}
	path := filepath.Join(plan.Dir, file)
	resolved, err := filepath.EvalSymlinks(path)
	info, statErr := os.Lstat(path)
	return err == nil && statErr == nil && info.Mode().IsRegular() && resolved == filepath.Join(directory, file)
}

func (plan *Plan) check() error {
	if plan.Replicas == 0 {
		plan.Replicas = 1
	}
	if plan.Closers == 0 {
		plan.Closers = 3
	}
	if plan.ClaimMinutes == 0 {
		plan.ClaimMinutes = 60
	}
	if plan.Name == "" || len(plan.Units) == 0 || plan.Replicas < 1 || plan.Closers < 1 {
		return fmt.Errorf("join needs a name, units, and replicas")
	}
	if !finiteNonNegative(plan.ClaimMinutes) || plan.ClaimMinutes == 0 {
		return fmt.Errorf("join claim_minutes must be finite and positive")
	}
	if (plan.ReplicaTolerance != nil && !finiteNonNegative(*plan.ReplicaTolerance)) ||
		(plan.ReplicaFloor != nil && !finiteNonNegative(*plan.ReplicaFloor)) {
		return fmt.Errorf("join replica tolerance and floor must be finite and non-negative")
	}
	if !strings.HasPrefix(plan.Store, "file://") {
		return fmt.Errorf("join store %q: expected file:///path", plan.Store)
	}
	names := append([]string{plan.Name}, plan.Units...)
	for name, identity := range plan.Identities {
		if identity.Key == "" {
			return fmt.Errorf("identity %s has no signing key", name)
		}
		names = append(names, name)
	}
	for _, name := range names {
		if model.ValidateName(name) != nil {
			return fmt.Errorf("%q must use lowercase letters, digits, '.', '_', and '-'", name)
		}
	}
	if !validRunName(plan.Name) {
		return fmt.Errorf("join name %q must not hold -r and four digits, which another run's models would read as their round", plan.Name)
	}
	// Derived names add round, unit, identity, and hash suffixes, so they must fit too.
	derived := []string{"merge-" + strings.Repeat("0", 12)}
	for _, unit := range append([]string{"all"}, plan.Units...) {
		for identity := range plan.Identities {
			derived = append(derived, unit+"-"+identity)
		}
	}
	for _, suffix := range derived {
		if name := published(roundModel(plan.Name, 0, suffix), strings.Repeat("0", 64)); model.ValidateName(name) != nil {
			return fmt.Errorf("join would name a model %s, over 64 characters; shorten the run, unit, or identity names", name)
		}
	}
	if slices.Contains(plan.Units, "all") || slices.Contains(plan.Units, "close") {
		return fmt.Errorf("units must not be named all, the bootstrap's unit, or close, the closing slots' name")
	}
	for _, unit := range plan.Units {
		if len(plan.UnitData[unit]) == 0 {
			return fmt.Errorf("unit %s needs sources", unit)
		}
	}
	if base := plan.Base; base != nil {
		if model.ValidateName(published(base.Model, strings.Repeat("0", 64))) != nil || !strings.HasPrefix(base.URL, "file://") || !validFiles(base.Files, base.ModelSHA256) {
			return fmt.Errorf("base needs a model name, a file:// url, its model_sha256, and every file's sha256, model.safetensors included")
		}
	}
	rounds := plan.Rounds
	if rounds.Pretrain < 0 || rounds.Posttrain < 0 || (plan.Base == nil && rounds.BootstrapTokens <= 0) ||
		(rounds.Pretrain > 0 && rounds.TokensPerRound <= 0) || (rounds.Posttrain > 0 && rounds.EpochsPerRound <= 0) {
		return fmt.Errorf("rounds need bootstrap_tokens (without a base), tokens_per_round for pretraining, and epochs_per_round for post-training")
	}
	seen := map[string]bool{}
	for _, gate := range plan.Gates {
		loss, evaluation := gate.HeldoutLossAtMost != nil, gate.Evaluation != "" || len(gate.Evaluator) > 0
		if (gate.After != "pretrain" && gate.After != "posttrain") || seen[gate.After] || gate.ExtraRounds < 0 || loss == evaluation ||
			(loss && !gate.HeldoutLossAtMost.valid(plan.Units)) ||
			(evaluation && (gate.Evaluation == "" || len(gate.Evaluator) == 0 || filepath.IsAbs(gate.Evaluation) || strings.Contains(gate.Evaluation, ".."))) {
			return fmt.Errorf("each gate names after (pretrain or posttrain, once each), and either heldout_loss_at_most (a number, or a number per unit) or an evaluation BOM in the run directory with its evaluator")
		}
		seen[gate.After] = true
	}
	if merge := plan.Merge; merge != nil && (merge.Method != model.OuterMethodDiLoCo || !modelweights.ValidOuterStep(merge.Momentum, merge.LearningRate)) {
		return fmt.Errorf("merge names method %s, a momentum from 0 to below 1, and a learning rate above 0 to 2", model.OuterMethodDiLoCo)
	}
	if file := plan.tokenizerFile(); file != "" && !plan.holds(file) {
		return fmt.Errorf("the tokenizer's artifact_path must name a file in the run directory, which pins it")
	}
	if (plan.Base == nil || rounds.Pretrain > 0) && stageNode(plan.Compose, "pre-training") == nil {
		return fmt.Errorf("a bootstrap or pretraining rounds need a pre-training stage")
	}
	if rounds.Posttrain > 0 && stageNode(plan.Compose, "fine-tuning") == nil {
		return fmt.Errorf("post-training rounds need a fine-tuning stage")
	}
	if rounds.Pretrain > 0 && plan.MinStepsPerRound > 0 {
		if steps, err := plan.pretrainSteps(); err != nil || steps < int64(plan.MinStepsPerRound) {
			return fmt.Errorf("pretraining rounds of %d steps are under min_steps_per_round %d (%v)", steps, plan.MinStepsPerRound, err)
		}
	}
	return nil
}

// tokenizerFile is the run file's tokenizer artifact_path, if it names one.
func (plan Plan) tokenizerFile() string {
	if path := mapGet(mapGet(mapGet(plan.Compose, "architecture"), "tokenizer"), "artifact_path"); path != nil {
		return path.Value
	}
	return ""
}

func finiteNonNegative(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0) && value >= 0
}

type Slot struct {
	Stage string
	Gate  *Gate
}

func (plan Plan) gate(stage string) *Gate {
	for index := range plan.Gates {
		if plan.Gates[index].After == stage {
			return &plan.Gates[index]
		}
	}
	return nil
}

func (plan Plan) stages() []string {
	slots, _ := plan.Schedule(nil)
	var stages []string
	for _, slot := range slots {
		stages = append(stages, slot.Stage)
	}
	return stages
}

// Schedule is every round the decided merges determine, a failed gate adding rounds of its stage.
func (plan Plan) Schedule(decided []*MergeRecord) ([]Slot, bool) {
	var slots []Slot
	if plan.Base == nil {
		slots = append(slots, Slot{Stage: "bootstrap"})
	}
	for _, segment := range []struct {
		stage  string
		rounds int
	}{{"pretrain", plan.Rounds.Pretrain}, {"posttrain", plan.Rounds.Posttrain}} {
		gate := plan.gate(segment.stage)
		for index := range segment.rounds {
			slot := Slot{Stage: segment.stage}
			if index == segment.rounds-1 {
				slot.Gate = gate
			}
			slots = append(slots, slot)
		}
		if gate == nil || segment.rounds == 0 {
			continue
		}
		for extra := 0; ; extra++ {
			last := len(slots) - 1
			if last >= len(decided) || decided[last] == nil {
				return slots, false // the gate's round is not decided yet; nothing after it is known
			}
			if result := decided[last].Gate; result != nil && result.Passed {
				break
			}
			if extra == gate.ExtraRounds {
				return slots, true // the gate never passed: the run stops here
			}
			slots = append(slots, Slot{Stage: segment.stage, Gate: gate})
		}
	}
	return slots, false
}

func (plan Plan) RoundUnits(stage string) []string {
	if stage == "bootstrap" {
		return []string{"all"}
	}
	return plan.Units
}

func (plan Plan) Tolerance() float64 {
	if plan.ReplicaTolerance == nil {
		return 0.25
	}
	return *plan.ReplicaTolerance
}

// Floor is the loss gap below which honest replicas always agree.
func (plan Plan) Floor() float64 {
	if plan.ReplicaFloor == nil {
		return 0.001
	}
	return *plan.ReplicaFloor
}

// Quorum is a majority of the closing slots.
func (plan Plan) Quorum() int {
	return plan.Closing()/2 + 1
}

// Closing is the plan's closers, or every identity if it has fewer.
func (plan Plan) Closing() int {
	if count := len(plan.Identities); count > 0 && count < plan.Closers {
		return count
	}
	return plan.Closers
}

// Pin is the SHA-256 of a manifest of the run file and every file its gates use.
func Pin(runDir string, plan Plan) (string, error) {
	files := []string{RunFile}
	if file := plan.tokenizerFile(); file != "" {
		files = append(files, file)
	}
	for _, gate := range plan.Gates {
		if gate.Evaluation != "" {
			files = append(files, gate.Evaluation)
		}
		for _, argument := range gate.Evaluator {
			if info, err := os.Stat(filepath.Join(runDir, argument)); err == nil && info.Mode().IsRegular() && !filepath.IsAbs(argument) && !strings.Contains(argument, "..") {
				files = append(files, argument)
			}
		}
	}
	var manifest strings.Builder
	for _, file := range files {
		data, err := os.ReadFile(filepath.Join(runDir, file))
		if err != nil {
			return "", err
		}
		digest := sha256.Sum256(data)
		fmt.Fprintf(&manifest, "%s %s\n", file, hex.EncodeToString(digest[:]))
	}
	digest := sha256.Sum256([]byte(manifest.String()))
	return hex.EncodeToString(digest[:]), nil
}

func (plan Plan) start() *MergeRecord {
	if plan.Base == nil {
		return nil
	}
	return &MergeRecord{Model: plan.Base.Model, ModelSHA256: plan.Base.ModelSHA256, Files: plan.Base.Files, URL: plan.Base.URL}
}
