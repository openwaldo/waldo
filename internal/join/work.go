// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package join

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/model"
)

func pieceSeed(parts ...any) int {
	words := make([]string, len(parts))
	for index, part := range parts {
		words[index] = fmt.Sprint(part)
	}
	digest := sha256.Sum256([]byte(strings.Join(words, "-")))
	return int(digest[0])<<16 | int(digest[1])<<8 | int(digest[2])
}

func (joiner *Joiner) modelName(number int, suffix string) string {
	return roundModel(joiner.plan.Name, number, suffix)
}

func roundModel(run string, number int, suffix string) string {
	return fmt.Sprintf("waldo-%s-r%04d-%s", run, number, suffix)
}

// environment runs waldo with the identity's config; workers read live settings, like gpu.throttle, from the user's.
func (joiner *Joiner) environment() []string {
	environment := append(os.Environ(), "WALDO_CONFIG="+joiner.config())
	if live, err := config.Path(); err == nil {
		environment = append(environment, "WALDO_LIVE_CONFIG="+live)
	}
	return environment
}

func (joiner *Joiner) waldo(ctx context.Context, args ...string) error {
	command := exec.CommandContext(ctx, joiner.Waldo, args...)
	command.Env = joiner.environment()
	command.Stdout, command.Stderr = joiner.Log, joiner.Log
	fmt.Fprintf(joiner.Log, "$ waldo %s\n", strings.Join(args, " "))
	if err := command.Run(); err != nil {
		return fmt.Errorf("waldo %s: %w", args[0]+" "+args[1], err)
	}
	return nil
}

func (joiner *Joiner) waldoOutput(ctx context.Context, args ...string) ([]byte, error) {
	command := exec.CommandContext(ctx, joiner.Waldo, args...)
	command.Env = joiner.environment()
	command.Stderr = joiner.Log
	fmt.Fprintf(joiner.Log, "$ waldo %s\n", strings.Join(args, " "))
	output, err := command.Output()
	if err != nil {
		return nil, fmt.Errorf("waldo %s: %w", strings.Join(args, " "), err)
	}
	return output, nil
}

func (joiner *Joiner) config() string {
	return filepath.Join(joiner.Home, "waldo-config.json")
}

func (joiner *Joiner) models() string {
	return filepath.Join(joiner.Home, "models")
}

// built is whether an earlier pass trained or merged name; a failed run's model holds only its start.
func (joiner *Joiner) built(name string) bool {
	inspection, err := model.Inspect(joiner.models(), name)
	return err == nil && (inspection.BOM.CurrentRunID != "" || model.IsMerge(inspection.Origin))
}

func savedStep(inspection model.Inspection) int64 {
	var step int64
	for _, run := range inspection.Runs {
		if run.State != model.RunFailed && run.Progress != nil {
			for _, checkpoint := range run.Progress.Checkpoints {
				step = max(step, checkpoint.Step)
			}
		}
	}
	return step
}

func (joiner *Joiner) train(ctx context.Context, name, text string) error {
	path := filepath.Join(joiner.workDir(), "composes", name+".yaml")
	// A model of this name trained from another compose, as after a run-file edit, is not this one.
	if previous, err := os.ReadFile(path); err == nil && string(previous) != text {
		if _, err := model.Inspect(joiner.models(), name); err == nil {
			fmt.Fprintf(joiner.Log, "   %s was trained from another compose; training it afresh\n", name)
			if err := joiner.waldo(ctx, "model", "rm", name); err != nil {
				return err
			}
		}
		if err := os.RemoveAll(filepath.Join(joiner.workDir(), "exports", name)); err != nil {
			return err
		}
	}
	if joiner.built(name) {
		fmt.Fprintf(joiner.Log, "   %s already trained\n", name)
		return nil
	}
	// A pass cut short resumes from its newest checkpoint; a run that failed outright starts over.
	if inspection, err := model.Inspect(joiner.models(), name); err == nil {
		fmt.Fprintf(joiner.Log, "   %s did not finish training; resuming it\n", name)
		resumed := joiner.waldo(ctx, "model", "continue", name)
		if resumed == nil && joiner.built(name) {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if saved := savedStep(inspection); saved > 1 {
			return fmt.Errorf("%s didn't resume from its checkpoint at step %d; it's kept for the next pass (waldo model rm starts it over): %v", name, saved, resumed)
		}
		fmt.Fprintf(joiner.Log, "   %s cannot resume; starting it over\n", name)
		if err := joiner.waldo(ctx, "model", "rm", name); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		return err
	}
	return joiner.waldo(ctx, "model", "train", name, path)
}

func (joiner *Joiner) maxTelemetry(name, column string) (float64, error) {
	runs, err := filepath.Glob(filepath.Join(joiner.models(), name, "runs", "*", "TELEMETRY.csv"))
	if err != nil || len(runs) == 0 {
		return 0, fmt.Errorf("model %s has no telemetry", name)
	}
	sort.Strings(runs)
	file, err := os.Open(runs[len(runs)-1])
	if err != nil {
		return 0, err
	}
	defer file.Close()
	rows, err := csv.NewReader(file).ReadAll()
	if err != nil || len(rows) == 0 {
		return 0, fmt.Errorf("read %s telemetry: %v", name, err)
	}
	index := slices.Index(rows[0], column)
	best := 0.0
	for _, row := range rows[1:] {
		if index >= 0 && index < len(row) {
			if value, err := strconv.ParseFloat(row[index], 64); err == nil && value > best {
				best = value
			}
		}
	}
	return best, nil
}

func (joiner *Joiner) export(ctx context.Context, name string) (string, error) {
	target := filepath.Join(joiner.workDir(), "exports", name)
	if _, err := os.Stat(filepath.Join(target, "model.safetensors")); err == nil {
		return target, nil
	}
	_ = os.RemoveAll(target)
	return target, joiner.waldo(ctx, "model", "export", name, target, "--format", "huggingface", "--allow-incomplete")
}

func fileHashes(directory string) (map[string]string, error) {
	entries, err := os.ReadDir(directory)
	if err != nil {
		return nil, err
	}
	result := map[string]string{}
	for _, entry := range entries {
		if !entry.Type().IsRegular() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		digest, err := hashFile(filepath.Join(directory, entry.Name()))
		if err != nil {
			return nil, err
		}
		result[entry.Name()] = digest
	}
	return result, nil
}

func hashFile(path string) (string, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	digest := sha256.New()
	if _, err := io.Copy(digest, file); err != nil {
		return "", err
	}
	return hex.EncodeToString(digest.Sum(nil)), nil
}

func (joiner *Joiner) store() string {
	return filepath.Join(strings.TrimPrefix(joiner.plan.Store, "file://"), joiner.plan.Name)
}

func (joiner *Joiner) publish(ctx context.Context, directory string) (string, error) {
	target := filepath.Join(joiner.store(), joiner.Identity, filepath.Base(directory))
	files, err := fileHashes(directory)
	if err != nil {
		return "", err
	}
	// A copy from an earlier pass serves only if it holds what this pass pins.
	if stored, err := fileHashes(target); err != nil || !maps.Equal(stored, files) {
		fmt.Fprintf(joiner.Log, "   publishing %s to %s\n", filepath.Base(directory), target)
		if err := os.RemoveAll(target); err != nil {
			return "", err
		}
		if err := copyDirectory(directory, target); err != nil {
			return "", err
		}
	}
	return "file://" + target, nil
}

// fetched is kept by publisher: closers of a round publish same-named packages with different metadata.
func (joiner *Joiner) fetched(identity, name string) string {
	if identity == "" {
		identity = "_plan" // the plan's own base; no identity name starts with _
	}
	return filepath.Join(joiner.workDir(), "fetched", identity, name)
}

func (joiner *Joiner) fetch(ctx context.Context, name, identity, sha string, files map[string]string, url string) (string, error) {
	if files["model.safetensors"] != sha {
		return "", fmt.Errorf("%s: its files and model_sha256 disagree", name)
	}
	target := joiner.fetched(identity, name)
	if actual, err := fileHashes(target); err == nil && sameFiles(actual, files) {
		return target, nil
	}
	fmt.Fprintf(joiner.Log, "   fetching %s\n", url)
	if err := (model.Puller{}).FetchPinned(ctx, url, files, target); err != nil {
		return "", fmt.Errorf("%s: %w", name, err)
	}
	return target, nil
}

func sameFiles(actual, pinned map[string]string) bool {
	for file, digest := range pinned {
		if actual[file] != digest {
			return false
		}
	}
	return true
}

// published is a network model's local name, by record name and weights, the same for every identity.
func published(name, sha256 string) string {
	return name + "-" + sha256[:12]
}

func (joiner *Joiner) ensure(name, directory string) error {
	if inspection, err := model.Inspect(joiner.models(), name); err == nil && (inspection.BOM.CurrentRunID != "" || inspection.BOM.CurrentOriginSHA256 != "") {
		return nil
	}
	// The origin names the package by its place in the runs repository, the same for every identity.
	source := model.OriginSource{Provider: "waldo-join", Repository: path.Join(joiner.run, name)}
	_, err := (model.Puller{Root: joiner.models()}).PullDirectory(name, directory, source)
	return err
}

// base imports the previous round's majority merge from any closer who signed it.
func (joiner *Joiner) base(ctx context.Context, state State, number int) (*MergeRecord, error) {
	if number == 0 {
		return joiner.planBase(ctx)
	}
	agreeing, _ := state.Rounds[number-1].Agreeing()
	var err error
	for _, record := range agreeing {
		var directory string
		if directory, err = joiner.fetch(ctx, record.Model, record.Identity, record.ModelSHA256, record.Files, record.URL); err != nil {
			fmt.Fprintf(joiner.Log, "   %v\n", err)
			continue
		}
		name := published(record.Model, record.ModelSHA256)
		if err := joiner.ensure(name, directory); err != nil {
			return nil, err
		}
		// A package's lineage isn't pinned, so one whose lineage disagrees with its closure is set aside.
		inspection, inspectErr := model.Inspect(joiner.models(), name)
		if err = inspectErr; err == nil {
			err = model.CheckHistory(inspection)
		}
		if err == nil {
			return &record, nil
		}
		fmt.Fprintf(joiner.Log, "   %s's package: %v\n", record.Identity, err)
		if err := joiner.waldo(ctx, "model", "rm", name); err != nil {
			return nil, err
		}
	}
	return nil, fmt.Errorf("round %d's merged weights could not be fetched from any closer who signed them: %w", number-1, err)
}

// planBase imports the plan's base, whose history must be complete; nil for a bootstrap.
func (joiner *Joiner) planBase(ctx context.Context) (*MergeRecord, error) {
	start := joiner.plan.start()
	if start == nil {
		return nil, nil
	}
	directory, err := joiner.fetch(ctx, start.Model, "", start.ModelSHA256, start.Files, start.URL)
	if err != nil {
		return nil, fmt.Errorf("the plan's base: %w", err)
	}
	name := published(start.Model, start.ModelSHA256)
	if err := joiner.ensure(name, directory); err != nil {
		return nil, err
	}
	inspection, err := model.Inspect(joiner.models(), name)
	if err != nil {
		return nil, err
	}
	closure, err := model.ModelClosure(inspection)
	if err != nil {
		return nil, err
	}
	if !closure.Complete {
		return nil, fmt.Errorf("the plan's base %s has an incompletely recorded training history; a run inherits it, so it must be complete", start.Model)
	}
	return start, nil
}

func (joiner *Joiner) contribute(ctx context.Context, state State, action Action) error {
	name := joiner.modelName(action.Round, action.Unit+"-"+joiner.Identity)
	fmt.Fprintf(joiner.Log, "\n== Round %d (%s), unit %s: %s trains %s ==\n", action.Round, action.Stage, action.Unit, joiner.Identity, name)
	base, err := joiner.base(ctx, state, action.Round)
	if err != nil {
		return err
	}
	baseName := ""
	if base != nil {
		baseName = published(base.Model, base.ModelSHA256)
	}
	budget, err := joiner.plan.budget(action.Stage)
	if err != nil {
		return err
	}
	text, err := joiner.plan.unitCompose(action.Stage, action.Unit, baseName, pieceSeed(joiner.plan.Name, action.Round, action.Unit), budget)
	if err != nil {
		return err
	}
	if err := joiner.train(ctx, name, text); err != nil {
		return err
	}
	export, err := joiner.export(ctx, name)
	if err != nil {
		return err
	}
	tokens, err := joiner.maxTelemetry(name, "tokens")
	if err != nil {
		return err
	}
	files, err := fileHashes(export)
	if err != nil {
		return err
	}
	url, err := joiner.publish(ctx, export)
	if err != nil {
		return err
	}
	record := Submission{
		Kind: SubmissionKind, Schema: RecordSchema, Run: joiner.plan.Name, Round: action.Round, Stage: action.Stage, Unit: action.Unit,
		Identity: joiner.Identity, Model: name, ModelSHA256: files["model.safetensors"], Files: files, Tokens: int64(tokens),
		URL: url, CreatedAt: joiner.timestamp(), Plan: joiner.planSHA256,
	}
	if base != nil {
		record.Base, record.BaseSHA256 = &base.Model, &base.ModelSHA256
	}
	path := filepath.Join(roundDir(joiner.runDir, action.Round), "submissions", action.Unit+"-"+joiner.Identity+".yaml")
	won, err := joiner.commit(ctx, path, record, fmt.Sprintf("%s round %d: %s by %s", joiner.plan.Name, action.Round, action.Unit, joiner.Identity))
	if err == nil && won {
		// The trained model, its checkpoints with it, is GBs where its export is MBs, and only the export is read again.
		if err := joiner.waldo(ctx, "model", "rm", name); err != nil {
			fmt.Fprintf(joiner.Log, "prune: %v\n", err)
		}
	}
	if err != nil || won {
		return err
	}
	return fmt.Errorf("round %d unit %s: the runs repo did not accept this submission", action.Round, action.Unit)
}

func (joiner *Joiner) timestamp() string {
	return joiner.Now().UTC().Format("2006-01-02T15:04:05+00:00")
}

// probe is the closer's own held-out loss on an export's weights, on the unit's held-out records.
func (joiner *Joiner) probe(ctx context.Context, stage, unit, export string, seed int) (model.Evaluation, error) {
	weights, err := hashFile(filepath.Join(export, "model.safetensors"))
	if err != nil {
		return model.Evaluation{}, err
	}
	name := published(filepath.Base(export), weights)
	if err := joiner.ensure(name, export); err != nil {
		return model.Evaluation{}, err
	}
	return joiner.score(ctx, stage, unit, name, seed)
}

func (joiner *Joiner) score(ctx context.Context, stage, unit, name string, seed int) (model.Evaluation, error) {
	text, err := joiner.plan.unitCompose(stage, unit, name, seed, probeBudget)
	if err != nil {
		return model.Evaluation{}, err
	}
	path := filepath.Join(joiner.workDir(), "composes", fmt.Sprintf("%s-probe-%d.yaml", name, seed))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return model.Evaluation{}, err
	}
	if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
		return model.Evaluation{}, err
	}
	output, err := joiner.waldoOutput(ctx, "--json", "model", "train", name, path, "--evaluate-only")
	if err != nil {
		return model.Evaluation{}, err
	}
	var evaluation model.Evaluation
	if err := json.Unmarshal(output, &evaluation); err != nil {
		return model.Evaluation{}, fmt.Errorf("read evaluation of %s: %w", name, err)
	}
	return evaluation, nil
}

// verify returns the replica most others agree with, or -1 without a majority; gaps are judged
// against each round's progress, since honest replicas improve alike and a free-rider doesn't.
func (joiner *Joiner) verify(ctx context.Context, stage, label string, exports []string, records []Submission, corpora []string, base *MergeRecord, round int, unit string) (int, []int, []int, *UnitEvidence, error) {
	seed := pieceSeed(joiner.plan.Name, round, unit)
	evidence := &UnitEvidence{Unit: unit}
	var start float64
	if base != nil {
		measured, err := joiner.probe(ctx, stage, unit, joiner.fetched(base.Identity, base.Model), seed)
		if err != nil {
			return -1, nil, nil, nil, err
		}
		start = measured.Loss
	} else {
		vocabulary := joiner.plan.vocabulary()
		if vocabulary < 2 {
			return -1, nil, nil, nil, fmt.Errorf("the run file's architecture needs vocabulary_size to judge bootstrap replicas")
		}
		start = math.Log(float64(vocabulary))
	}
	evidence.StartLoss = start
	losses := make([]float64, len(exports))
	for index, export := range exports {
		measured, err := joiner.probe(ctx, stage, unit, export, seed)
		if err != nil {
			return -1, nil, nil, nil, err
		}
		losses[index] = measured.Loss
		evidence.EvaluationSetSHA256, evidence.CorpusBOMSHA256 = measured.Set.SHA256, measured.CorpusBOMSHA256
		evidence.Replicas = append(evidence.Replicas, ReplicaEvidence{Identity: records[index].Identity, ModelSHA256: records[index].ModelSHA256, HeldoutLoss: measured.Loss})
	}
	fmt.Fprintf(joiner.Log, "   round start probe loss %.4f on this unit's data\n", start)
	var elsewhere []int
	eligible := len(exports)
	for index := range exports {
		if corpora[index] != evidence.CorpusBOMSHA256 {
			elsewhere = append(elsewhere, index)
			eligible--
			fmt.Fprintf(joiner.Log, "   replica %d trained on corpus %.12s, not this unit's %.12s\n", index+1, corpora[index], evidence.CorpusBOMSHA256)
		}
	}
	agree := make([]int, len(exports))
	for first := range exports {
		for second := first + 1; second < len(exports); second++ {
			if slices.Contains(elsewhere, first) || slices.Contains(elsewhere, second) {
				continue
			}
			progress := math.Max(math.Max(start-losses[first], start-losses[second]), 1e-9)
			gap := math.Abs(losses[first]-losses[second]) / progress
			close := gap <= joiner.plan.Tolerance() || math.Abs(losses[first]-losses[second]) <= joiner.plan.Floor()
			verdict := "DISAGREE"
			if close {
				verdict = "agree"
				agree[first]++
				agree[second]++
			}
			measure := fmt.Sprintf("gap %.0f%% of the round's progress", gap*100)
			if progress <= 1e-9 {
				measure = fmt.Sprintf("no progress; gap %.4f", math.Abs(losses[first]-losses[second]))
			}
			fmt.Fprintf(joiner.Log, "   replicas %d vs %d: probe loss %.4f vs %.4f (%s)  %s\n",
				first+1, second+1, losses[first], losses[second], measure, verdict)
		}
	}
	var accepted, rejected []string
	var disagreeing []int
	winner := -1
	for index, count := range agree {
		if slices.Contains(elsewhere, index) {
			continue
		}
		if count >= eligible/2 {
			if winner < 0 || count > agree[winner] {
				winner = index
			}
			accepted = append(accepted, strconv.Itoa(index+1))
		} else {
			rejected = append(rejected, strconv.Itoa(index+1))
			disagreeing = append(disagreeing, index)
		}
	}
	if len(accepted) <= eligible/2 || eligible < joiner.plan.Replicas/2+1 {
		fmt.Fprintf(joiner.Log, "%s: no majority of replicas agree within %.0f%% of the round's progress; not merging\n", label, joiner.plan.Tolerance()*100)
		return -1, nil, elsewhere, evidence, nil
	}
	message := fmt.Sprintf("   %s: accepted replica %d", label, winner+1)
	if len(rejected) > 0 {
		message += ", rejected replica " + strings.Join(rejected, ", ")
	}
	fmt.Fprintln(joiner.Log, message)
	return winner, disagreeing, elsewhere, evidence, nil
}

// checkProvenance checks a submission's closure is the round base's plus its one run, and returns that run.
func (joiner *Joiner) checkProvenance(record Submission, directory string, base *MergeRecord) (model.RunBOM, error) {
	name := published(record.Model, record.ModelSHA256)
	if err := joiner.ensure(name, directory); err != nil {
		return model.RunBOM{}, err
	}
	inspection, err := model.Inspect(joiner.models(), name)
	if err != nil {
		return model.RunBOM{}, err
	}
	var parent *model.Inspection
	if base != nil {
		inspected, err := model.Inspect(joiner.models(), published(base.Model, base.ModelSHA256))
		if err != nil {
			return model.RunBOM{}, err
		}
		parent = &inspected
	}
	if err := model.CheckClosure(inspection, parent); err != nil {
		return model.RunBOM{}, err
	}
	runs, err := model.PublishedRunBOMs(inspection)
	if err != nil {
		return model.RunBOM{}, err
	}
	if len(runs) != 1 {
		return model.RunBOM{}, fmt.Errorf("a unit trains in one run, and %s carries %d run BOMs", record.Model, len(runs))
	}
	return runs[0], nil
}

// budgets sets aside replicas trained with other parameters or another step count than the unit's.
func (joiner *Joiner) budgets(stage, unit string, exports []string, present []Submission, runs []model.RunBOM, refused []DroppedUnit) ([]string, []Submission, []model.RunBOM, []DroppedUnit) {
	steps := int64(0)
	if stage == "pretrain" {
		steps, _ = joiner.plan.pretrainSteps()
	}
	counts := map[string]int{}
	keys := make([]string, len(runs))
	for index, run := range runs {
		data, _ := json.Marshal(run.Parameters)
		keys[index] = string(data)
		counts[keys[index]]++
	}
	var keptExports []string
	var keptPresent []Submission
	var keptRuns []model.RunBOM
	for index, run := range runs {
		reason := ""
		if counts[keys[index]]*2 <= len(runs) {
			reason = "its run's training parameters differ from a majority of replicas'"
		} else if steps > 0 && run.Parameters.Steps != steps {
			reason = fmt.Sprintf("its run trained %d steps; the plan gives this unit %d", run.Parameters.Steps, steps)
		}
		if reason != "" {
			refused = append(refused, DroppedUnit{Unit: unit, Reason: reason, Identities: []string{present[index].Identity}})
			continue
		}
		keptExports, keptPresent, keptRuns = append(keptExports, exports[index]), append(keptPresent, present[index]), append(keptRuns, run)
	}
	return keptExports, keptPresent, keptRuns, refused
}

// screen sets aside replicas that can't be judged on loss: another start, or other tokens trained.
// Identical weights are agreement, not copying; the same hardware and software reproduce them.
func screen(records []Submission, base *MergeRecord) ([]Submission, []DroppedUnit) {
	var kept []Submission
	var refused []DroppedUnit
	refuse := func(record Submission, reason string) {
		refused = append(refused, DroppedUnit{Unit: record.Unit, Reason: reason, Identities: []string{record.Identity}})
	}
	tokens := map[int64]int{}
	for _, record := range records {
		tokens[record.Tokens]++
	}
	for _, record := range records {
		switch {
		case (base == nil) != (record.BaseSHA256 == nil) || (base != nil && *record.BaseSHA256 != base.ModelSHA256):
			refuse(record, "it did not start from the round's merged weights")
		case tokens[record.Tokens]*2 <= len(records):
			refuse(record, "its tokens trained differ from a majority of replicas'")
		default:
			kept = append(kept, record)
		}
	}
	return kept, refused
}

func (joiner *Joiner) close(ctx context.Context, state State, action Action) error {
	fmt.Fprintf(joiner.Log, "\n== Round %d (%s): %s closes it, one of %d closers ==\n", action.Round, action.Stage, joiner.Identity, joiner.plan.Closing())
	base, err := joiner.base(ctx, state, action.Round)
	if err != nil {
		return err
	}
	round := state.Rounds[action.Round]
	var accepted []Submission
	var evidence []UnitEvidence
	var rejected []DroppedUnit
	dropped := []DroppedUnit{}
	for _, unit := range joiner.plan.RoundUnits(action.Stage) {
		records := round.replicas(unit, joiner.plan.Replicas)
		var identities []string
		for _, record := range records {
			identities = append(identities, record.Identity)
		}
		kept, refused := screen(records, base)
		var exports []string
		var present []Submission
		var runs []model.RunBOM
		for _, record := range kept {
			directory, err := joiner.fetch(ctx, record.Model, record.Identity, record.ModelSHA256, record.Files, record.URL)
			if err != nil {
				fmt.Fprintf(joiner.Log, "   %v\n", err)
				refused = append(refused, DroppedUnit{Unit: unit, Reason: "its files could not be fetched and checked", Identities: []string{record.Identity}})
				continue
			}
			run, err := joiner.checkProvenance(record, directory, base)
			if err != nil {
				fmt.Fprintf(joiner.Log, "   %s's %s: %v\n", record.Identity, unit, err)
				refused = append(refused, DroppedUnit{Unit: unit, Reason: "its training provenance does not check: " + err.Error(), Identities: []string{record.Identity}})
				continue
			}
			exports = append(exports, directory)
			present = append(present, record)
			runs = append(runs, run)
		}
		exports, present, runs, refused = joiner.budgets(action.Stage, unit, exports, present, runs, refused)
		var corpora []string
		for _, run := range runs {
			corpora = append(corpora, run.CorpusBOMSHA256)
		}
		rejected = append(rejected, refused...)
		if len(present) < joiner.plan.Replicas/2+1 {
			dropped = append(dropped, DroppedUnit{Unit: unit, Reason: fmt.Sprintf("%d of %d replicas left after rejections", len(present), joiner.plan.Replicas), Identities: identities})
			continue
		}
		winner, disagreeing, elsewhere, unitEvidence, err := joiner.verify(ctx, action.Stage, "unit "+unit, exports, present, corpora, base, action.Round, unit)
		if unitEvidence != nil {
			evidence = append(evidence, *unitEvidence)
		}
		if err != nil {
			return err
		}
		for _, index := range elsewhere {
			rejected = append(rejected, DroppedUnit{Unit: unit, Reason: "its run BOM records a corpus selection other than its unit's", Identities: []string{present[index].Identity}})
		}
		if winner < 0 {
			dropped = append(dropped, DroppedUnit{Unit: unit, Reason: "replicas disagree", Identities: identities})
			continue
		}
		for _, index := range disagreeing {
			rejected = append(rejected, DroppedUnit{Unit: unit, Reason: "its held-out loss disagrees with the other replicas", Identities: []string{present[index].Identity}})
		}
		accepted = append(accepted, present[winner])
	}
	if len(accepted) == 0 {
		return fmt.Errorf("round %d: no unit was accepted; the run cannot continue without new submissions", action.Round)
	}
	previous, carry := joiner.plan.outerFrom(action.Round, base)
	name := joiner.modelName(action.Round, "merge-"+joiner.plan.mergeDigest(accepted, previous, carry))
	target := filepath.Join(joiner.workDir(), "exports", name)
	method := "single"
	if _, err := os.Stat(filepath.Join(target, "model.safetensors")); os.IsNotExist(err) {
		_ = os.RemoveAll(target)
		if len(accepted) == 1 {
			if err := copyDirectory(joiner.fetched(accepted[0].Identity, accepted[0].Model), target); err != nil {
				return err
			}
		} else if err := joiner.merge(ctx, name, accepted, target, previous, carry); err != nil {
			return err
		}
	}
	if len(accepted) > 1 && previous != "" {
		method = joiner.plan.Merge.Method
	} else if len(accepted) > 1 {
		method = "weighted-mean-f32-v1"
	}
	if err := joiner.ensure(name, target); err != nil {
		return err
	}
	fmt.Fprintf(joiner.Log, "-- Merge round %d: %d units accepted, %d dropped\n", action.Round, len(accepted), len(dropped))
	// The merge on each unit's held-out records, as its replicas were: the round's own loss curve, and the gate's.
	losses := map[string]float64{}
	for index := range evidence {
		measured, err := joiner.score(ctx, action.Stage, evidence[index].Unit, name, pieceSeed(joiner.plan.Name, action.Round, evidence[index].Unit))
		if err != nil {
			return err
		}
		evidence[index].MergedLoss, losses[evidence[index].Unit] = &measured.Loss, measured.Loss
		fmt.Fprintf(joiner.Log, "   merged held-out loss %.4f on %s's data\n", measured.Loss, evidence[index].Unit)
	}
	if err := joiner.writeRound(target, action, base, method, accepted); err != nil {
		return err
	}
	var gate *GateResult
	if action.Round < len(state.Slots) && state.Slots[action.Round].Gate != nil {
		if gate, err = joiner.checkGate(ctx, *state.Slots[action.Round].Gate, action, name, target, losses); err != nil {
			return err
		}
	}
	files, err := fileHashes(target)
	if err != nil {
		return err
	}
	url, err := joiner.publish(ctx, target)
	if err != nil {
		return err
	}
	record := MergeRecord{
		Kind: MergeKind, Schema: RecordSchema, Run: joiner.plan.Name, Round: action.Round, Stage: action.Stage, Identity: joiner.Identity,
		Method: method, Dropped: dropped, Rejected: rejected, Evidence: evidence, Gate: gate, Model: name, ModelSHA256: files["model.safetensors"], Files: files, URL: url, ClosedAt: joiner.timestamp(), Plan: joiner.planSHA256,
	}
	if base != nil {
		record.Base, record.BaseSHA256 = &base.Model, &base.ModelSHA256
	}
	for _, submission := range accepted {
		record.Accepted = append(record.Accepted, AcceptedUnit{Unit: submission.Unit, Identity: submission.Identity, Model: submission.Model, ModelSHA256: submission.ModelSHA256, Tokens: submission.Tokens})
	}
	path := filepath.Join(roundDir(joiner.runDir, action.Round), "merges", joiner.Identity+".yaml")
	won, err := joiner.commit(ctx, path, record, fmt.Sprintf("%s round %d: merge by %s", joiner.plan.Name, action.Round, joiner.Identity))
	if err != nil {
		return err
	}
	if !won {
		return fmt.Errorf("round %d: the runs repo did not accept this merge", action.Round)
	}
	return nil
}

const GateReportFile = "GATE-REPORT.json"

// checkGate measures the merge against the round's gate: a held-out loss, or an evaluation through waldo model gate.
// losses are the merge's held-out losses the closer scored already; a unit the round dropped is scored here.
func (joiner *Joiner) checkGate(ctx context.Context, gate Gate, action Action, name, target string, losses map[string]float64) (*GateResult, error) {
	result := &GateResult{After: gate.After}
	if limit := gate.HeldoutLossAtMost; limit != nil {
		result.Units = map[string]float64{}
		for _, unit := range joiner.plan.RoundUnits(action.Stage) {
			loss, scored := losses[unit]
			if !scored {
				measured, err := joiner.score(ctx, action.Stage, unit, name, pieceSeed(joiner.plan.Name, action.Round, unit))
				if err != nil {
					return nil, err
				}
				loss = measured.Loss
			}
			result.Units[unit] = loss
		}
		mean, passed := limit.passed(result.Units)
		result.Value, result.Passed = &mean, passed
		if limit.Mean != nil {
			fmt.Fprintf(joiner.Log, "   gate after %s: held-out loss %.4f, at most %.4f: passed %t\n", gate.After, mean, *limit.Mean, passed)
		} else {
			for _, unit := range slices.Sorted(maps.Keys(limit.Units)) {
				fmt.Fprintf(joiner.Log, "   gate after %s: %s held-out loss %.4f, at most %.4f\n", gate.After, unit, result.Units[unit], limit.Units[unit])
			}
			fmt.Fprintf(joiner.Log, "   gate after %s: passed %t\n", gate.After, passed)
		}
		return result, nil
	}
	scratch, err := os.MkdirTemp("", "waldo-join-gate-*")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(scratch)
	evaluation := filepath.Join(joiner.runDir, gate.Evaluation)
	results := filepath.Join(scratch, "results.json")
	command := exec.CommandContext(ctx, gate.Evaluator[0], append(append([]string{}, gate.Evaluator[1:]...), name, evaluation, results)...)
	command.Dir = joiner.runDir
	command.Env = append(joiner.environment(), "WALDO="+joiner.Waldo)
	command.Stdout, command.Stderr = joiner.Log, joiner.Log
	fmt.Fprintf(joiner.Log, "$ %s %s %s %s\n", strings.Join(gate.Evaluator, " "), name, gate.Evaluation, results)
	if err := command.Run(); err != nil {
		return nil, fmt.Errorf("gate after %s: evaluator: %w", gate.After, err)
	}
	report := filepath.Join(target, GateReportFile)
	_ = os.Remove(report)
	// waldo model gate exits non-zero on a failure; its output is kept back unless it wrote no report.
	command = exec.CommandContext(ctx, joiner.Waldo, "--json", "model", "gate", name, evaluation, results, report)
	command.Env = joiner.environment()
	var gateOutput bytes.Buffer
	command.Stdout, command.Stderr = io.Discard, &gateOutput
	fmt.Fprintf(joiner.Log, "$ waldo model gate %s %s %s %s\n", name, gate.Evaluation, filepath.Base(results), GateReportFile)
	_ = command.Run()
	data, err := os.ReadFile(report)
	if err != nil {
		return nil, fmt.Errorf("gate after %s: waldo model gate wrote no report: %s", gate.After, bytes.TrimSpace(gateOutput.Bytes()))
	}
	var written struct {
		Promotion struct {
			Passed   bool     `json:"passed"`
			Failures []string `json:"failures"`
		} `json:"promotion"`
	}
	if err := json.Unmarshal(data, &written); err != nil {
		return nil, fmt.Errorf("gate after %s: read report: %w", gate.After, err)
	}
	result.Passed, result.Report = written.Promotion.Passed, GateReportFile
	fmt.Fprintf(joiner.Log, "   gate after %s: evaluation passed %t %v\n", gate.After, result.Passed, written.Promotion.Failures)
	return result, nil
}

func (joiner *Joiner) writeRound(target string, action Action, base *MergeRecord, method string, accepted []Submission) error {
	round := RoundRecord{Kind: "openwaldo-bom", Schema: 1, Subject: "join-round",
		Run: joiner.plan.Name, Round: action.Round, Stage: action.Stage, PlanSHA256: joiner.planSHA256, Method: method}
	if base != nil {
		round.BaseSHA256 = &base.ModelSHA256
	}
	for _, submission := range accepted {
		path := filepath.Join(roundDir(joiner.runDir, action.Round), "submissions", submission.Unit+"-"+submission.Identity+".yaml")
		digest, err := hashFile(path)
		if err != nil {
			return err
		}
		relative, err := filepath.Rel(joiner.clone, path)
		if err != nil {
			return err
		}
		round.Accepted = append(round.Accepted, RoundSubmission{Unit: submission.Unit, Identity: submission.Identity,
			ModelSHA256: submission.ModelSHA256, Record: filepath.ToSlash(relative), RecordSHA256: digest})
	}
	data, err := json.MarshalIndent(round, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(target, model.RoundFile), append(data, '\n'), 0o644)
}

// merge composes the accepted exports' token-weighted merge, whose lineage carries to the next round, and the plan's
// outer step from previous, the round's base, when it names one.
func (joiner *Joiner) merge(ctx context.Context, name string, accepted []Submission, target, previous string, carry bool) error {
	for _, submission := range accepted {
		if err := joiner.ensure(published(submission.Model, submission.ModelSHA256), joiner.fetched(submission.Identity, submission.Model)); err != nil {
			return err
		}
	}
	text, err := joiner.plan.mergeCompose(accepted, previous, carry)
	if err != nil {
		return err
	}
	if err := joiner.train(ctx, name, text); err != nil {
		return err
	}
	_, err = joiner.export(ctx, name)
	return err
}

// The plan's outer step goes from the round's base, carrying the momentum its package holds after a segment's first
// round, and in its first round too when the plan carries it across segments. A round of one unit takes it whole, so
// the next round's momentum starts again at 0.
func (plan Plan) outerFrom(round int, base *MergeRecord) (previous string, carry bool) {
	if plan.Merge == nil || base == nil {
		return "", false
	}
	return published(base.Model, base.ModelSHA256), (round > 0 || plan.Merge.AcrossSegments) && base.Files[model.MomentumFile] != ""
}

// mergeDigest names a merge by what makes it, so a merge made another way is never reused for it: the units it merges
// and, when more than one steps from previous, the plan's step.
func (plan Plan) mergeDigest(accepted []Submission, previous string, carry bool) string {
	digest := sha256.New()
	for _, submission := range accepted {
		fmt.Fprintf(digest, "%s %s\n", submission.Unit, submission.ModelSHA256)
	}
	if len(accepted) > 1 && previous != "" {
		fmt.Fprintf(digest, "outer %s %v %v %s %t\n", plan.Merge.Method, plan.Merge.Momentum, plan.Merge.LearningRate, previous, carry)
	}
	return hex.EncodeToString(digest.Sum(nil))[:12]
}

// mergeCompose is the merge's compose: the outer step from previous, carrying its momentum if carry, unless previous
// is empty.
func (plan Plan) mergeCompose(accepted []Submission, previous string, carry bool) (string, error) {
	interaction, err := plan.interaction()
	if err != nil {
		return "", err
	}
	text := "kind: waldo-model-compose\nschema: 1\n" + interaction + "base:\n  merge:\n"
	for _, submission := range accepted {
		text += fmt.Sprintf("    - model: %s\n      weight: %d\n", published(submission.Model, submission.ModelSHA256), submission.Tokens)
	}
	if previous != "" {
		outer := plan.Merge
		text += fmt.Sprintf("  outer:\n    method: %s\n    momentum: %v\n    learning_rate: %v\n    previous: %s\n    carry_momentum: %t\n", outer.Method, outer.Momentum, outer.LearningRate, previous, carry)
	}
	return text, nil
}

func copyDirectory(source, target string) error {
	entries, err := os.ReadDir(source)
	if err != nil {
		return err
	}
	partial := target + ".partial"
	_ = os.RemoveAll(partial)
	if err := os.MkdirAll(partial, 0o755); err != nil {
		return err
	}
	for _, entry := range entries {
		if entry.Type().IsRegular() && !strings.HasPrefix(entry.Name(), ".") {
			if err := copyFile(filepath.Join(source, entry.Name()), filepath.Join(partial, entry.Name())); err != nil {
				return err
			}
		}
	}
	if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
		return err
	}
	return os.Rename(partial, target)
}

func copyFile(source, target string) error {
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.Create(target)
	if err != nil {
		return err
	}
	if _, err := io.Copy(output, input); err != nil {
		_ = output.Close()
		return err
	}
	return output.Close()
}
