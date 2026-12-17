// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/training"
	"gopkg.in/yaml.v3"
)

const externalComposeFixture = `kind: waldo-model-compose
schema: 1
trainer:
  source:
    repository: https://example.com/trainers.git
    commit: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
    path: trainers/tiny
  environment: cpu
architecture:
  model_type: example
  custom_width: 37
stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    filter:
      slice: {index: 0, count: 2}
    corpora: [example]
    parameters:
      tokens: 128
      batch_size: 2
      sequence_length: 32
      seed: 7
      evaluation_seed: 17
      artifact_selection: final
      external_trainer_parameters:
        optimizer: custom
        learning_rate: 0.002
`

func loadExternalFixture(t *testing.T, text string) (Compose, error) {
	t.Helper()
	file := filepath.Join(t.TempDir(), "compose.yaml")
	if err := os.WriteFile(file, []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
	c, _, err := LoadCompose(file)
	return c, err
}

func TestExternalComposeSchemaOne(t *testing.T) {
	c, err := loadExternalFixture(t, externalComposeFixture)
	if err != nil {
		t.Fatal(err)
	}
	if c.Schema != 1 || c.Architecture.External.Values["custom_width"] != 37 || c.Stages[0].Filter.Slice == nil {
		t.Fatalf("lost compose facts: %+v", c)
	}
	p, err := c.Stages[0].ResolveParameters()
	if err != nil {
		t.Fatal(err)
	}
	if p.Optimizer != (training.Optimizer{}) || p.Schedule != (training.Schedule{}) || p.LearningRate != 0 || p.GradientAccumulation != 0 || p.ComputePrecision != "" {
		t.Fatalf("built-in defaults leaked: %+v", p)
	}
	if p.Steps != 2 || p.BatchSize != 2 || p.EvaluationSeed() != 17 || p.ArtifactSelection != "final" {
		t.Fatalf("lost data policy: %+v", p)
	}
	for _, format := range []string{"json", "yaml"} {
		t.Run(format, func(t *testing.T) {
			var data []byte
			var err error
			if format == "json" {
				data, err = json.Marshal(c)
			} else {
				data, err = yaml.Marshal(c)
			}
			if err != nil {
				t.Fatal(err)
			}
			reread, err := loadExternalFixture(t, string(data))
			if err != nil {
				t.Fatalf("roundtrip: %v\n%s", err, data)
			}
			first, _ := json.Marshal(c)
			second, _ := json.Marshal(reread)
			if !bytes.Equal(first, second) {
				t.Fatalf("compose identity changed\n%s\n%s", first, second)
			}
		})
	}
}

func TestExternalComposeRefusals(t *testing.T) {
	for name, text := range map[string]string{
		"outer-zero-learning-rate": strings.Replace(externalComposeFixture, "      tokens: 128", "      learning_rate: 0\n      tokens: 128", 1),
		"outer-false-compile":      strings.Replace(externalComposeFixture, "      tokens: 128", "      compile: false\n      tokens: 128", 1),
		"override-seed":            strings.Replace(externalComposeFixture, "        optimizer: custom", "        seed: 9", 1),
		"override-evaluation":      strings.Replace(externalComposeFixture, "        optimizer: custom", "        evaluation: {}", 1),
		"batch-alias":              strings.Replace(externalComposeFixture, "batch_size: 2", "global_batch_sequences: 2", 1),
		"unknown-top":              externalComposeFixture + "surprise: true\n",
		"unknown-source":           strings.Replace(externalComposeFixture, "  environment: cpu", "  surprise: true\n  environment: cpu", 1),
		"legacy-recipe":            strings.Replace(externalComposeFixture, "    parameters:", "    recipe: {}\n    parameters:", 1),
		"credential":               strings.Replace(externalComposeFixture, "https://example.com", "https://user:secret@example.com", 1),
		"branch":                   strings.Replace(externalComposeFixture, strings.Repeat("a", 40), "main", 1),
		"path-escape":              strings.Replace(externalComposeFixture, "path: trainers/tiny", "path: ../tiny", 1),
		"merge":                    externalComposeFixture + "base:\n  merge: [{model: one}, {model: two}]\n",
		"source":                   externalComposeFixture + "base:\n  source: huggingface://org/repo@" + strings.Repeat("a", 40) + "\n",
		"join":                     externalComposeFixture + "join: {}\n",
		"second-document":          externalComposeFixture + "---\nkind: other\n",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := loadExternalFixture(t, text); err == nil {
				t.Fatal("accepted invalid external compose")
			}
		})
	}
	native := Compose{Kind: "waldo-model-compose", Schema: 1, Architecture: testArchitecture(), Stages: []Stage{testStage("pretrain")}}
	native.Stages[0].Parameters.ExternalTrainerParameters = map[string]any{"optimizer": "custom"}
	if err := native.Validate(); err == nil || !strings.Contains(err.Error(), "requires a top-level trainer") {
		t.Fatalf("native map refusal: %v", err)
	}
}

// externalRecordFixture writes schema-1 lifecycle records, without executing an
// application. Stage 4 owns application resolution and training execution.
func externalRecordFixture(t *testing.T, root, name string, parent *Inspection) Inspection {
	t.Helper()
	c, err := loadExternalFixture(t, externalComposeFixture)
	if err != nil {
		t.Fatal(err)
	}
	p := c.Stages[0].Parameters
	resolved, err := c.Stages[0].ResolveParameters()
	if err != nil {
		t.Fatal(err)
	}
	prepared := preparedFixture(t, testStage("pretrain"))
	corpusHash, _ := hashJSON(prepared.BOM)
	architectureHash, _ := hashJSON(c.Architecture)
	parametersHash, _ := hashJSON(p.ExternalTrainerParameters)
	plan := Plan{Kind: ExternalPlanKind, Schema: 1, Name: name, Architecture: c.Architecture, ArchitectureSHA256: architectureHash,
		Trainer:        &ApplicationSourcePin{Source: c.Trainer.Source, Tree: strings.Repeat("b", 40), ManifestSHA256: strings.Repeat("c", 64)},
		Environment:    &ApplicationEnvironment{Name: "cpu", Kind: "python-lock", LockSHA256: strings.Repeat("d", 64), InterpreterVersion: "3.12.3"},
		TrainerSchemas: &TrainerSchemas{ArchitectureDocument: `{"type":"object"}`, ParametersDocument: `{"type":"object"}`, ArchitectureSHA256: application.Digest([]byte(`{"type":"object"}`)), ParametersSHA256: application.Digest([]byte(`{"type":"object"}`))}, Output: "safetensors",
		Stages: []PlannedStage{{Name: "pretrain", Type: "pre-training", Objective: "causal-language-modeling", CorpusBOMSHA256: corpusHash, Parameters: p, ExternalTrainerParametersSHA256: parametersHash}},
	}
	if parent != nil {
		pin := parent.Model.Runs[0]
		artifact := pin.Artifacts[0]
		artifact.Path = "base/model.safetensors"
		plan.Parent = &ModelParent{Model: parent.Model.Name, ModelID: parent.Model.ID, RunID: pin.ID, RunBOMSHA256: pin.BOMSHA256, Artifact: artifact}
	}
	planHash, _ := hashJSON(plan)
	record := ModelRecord{Kind: ExternalModelKind, Schema: 1, ID: planHash, Name: name, PlanSHA256: planHash, Architecture: c.Architecture, ArchitectureSHA256: architectureHash, Created: "2026-01-01T00:00:00Z", Updated: "2026-01-01T00:00:00Z", Parent: plan.Parent}
	bom := RunBOM{Kind: ExternalBOMKind, Schema: 1, Subject: "training-run", ID: "run1", ModelID: planHash, Stage: "pretrain", StageType: "pre-training", Ordinal: 1, Objective: "causal-language-modeling", ArchitectureSHA256: architectureHash, CorpusBOMSHA256: corpusHash, CorpusBOM: prepared.BOM, Parameters: resolved, ExternalTrainerParametersSHA256: parametersHash,
		Execution:     training.Execution{Backend: training.Identity{Name: "external", Revision: "1"}, Runtime: "python 3.12.3", Nodes: 1, WorldSize: 1, External: &training.ExternalExecution{Profile: "single-process", Launcher: "python", Determinism: "seeded", Batch: training.ExternalBatch{MicroBatchSequences: 2, AccumulationSteps: 1}}},
		EvaluationSet: &training.EvaluationSet{Selection: resolved.Evaluation.Selection, Seed: resolved.EvaluationSeed(), Records: 1, TokenTargets: 4, TextBytes: 4, SHA256: strings.Repeat("a", 64)},
	}
	if parent != nil {
		bom.Initialization = &training.Initialization{SourceType: "run", SourceID: parent.Model.ID, SourceRunID: "run1", Artifact: plan.Parent.Artifact}
	}
	bomHash, _ := hashJSON(bom)
	weights := waldoWeights(lineageArchitecture(), nil, name)
	artifact := training.Artifact{Path: "artifacts/model.safetensors", SHA256: sha256Hex(weights), Bytes: int64(len(weights))}
	observation := &training.Observation{Steps: 2, ConsumedTokens: 128, Artifacts: []training.Artifact{artifact}}
	observationHash, _ := hashJSON(observation)
	pin := RunPin{ID: "run1", Stage: "pretrain", Ordinal: 1, BOMSHA256: bomHash, State: RunComplete, Backend: bom.Execution.Backend, ObservationSHA256: observationHash, Artifacts: observation.Artifacts}
	record.Runs = []RunPin{pin}
	run := RunRecord{Kind: ExternalRunKind, Schema: 1, ID: "run1", State: RunComplete, BOMSHA256: bomHash, Planned: record.Created, Started: record.Created, Finished: record.Updated, Observation: observation}
	directory := filepath.Join(root, name)
	runDirectory := filepath.Join(directory, "runs", runDirectoryName(pin))
	if err := os.MkdirAll(filepath.Join(runDirectory, "artifacts"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runDirectory, artifact.Path), weights, 0644); err != nil {
		t.Fatal(err)
	}
	if parent != nil {
		source := filepath.Join(parent.Path, "runs", runDirectoryName(parent.Model.Runs[0]), parent.Model.Runs[0].Artifacts[0].Path)
		if err := copyArtifactFile(source, filepath.Join(directory, plan.Parent.Artifact.Path)); err != nil {
			t.Fatal(err)
		}
	}
	for file, value := range map[string]any{"PLAN.json": plan, "MODEL.json": record, "MODEL-BOM.json": modelBOM(record), filepath.Join("runs", runDirectoryName(pin), "RUN.json"): run, filepath.Join("runs", runDirectoryName(pin), "RUN-BOM.json"): bom} {
		if err := writeJSONAtomic(filepath.Join(directory, file), value); err != nil {
			t.Fatal(err)
		}
	}
	inspection, err := Inspect(root, name)
	if err != nil {
		t.Fatal(err)
	}
	if parent != nil {
		if err := fillLineage(root, inspection, parent, nil); err != nil {
			t.Fatal(err)
		}
	}
	return inspection
}

func TestExternalRecordsRoundTripAndClosure(t *testing.T) {
	root := t.TempDir()
	parent := externalRecordFixture(t, root, "parent", nil)
	child := externalRecordFixture(t, root, "child", &parent)
	holdsRuns(t, modelHistory(root, child, "run1"), parent, child)
	closure, err := ModelClosure(child)
	if err != nil {
		t.Fatal(err)
	}
	if !closure.Complete || len(closure.Corpora) != 1 || closure.Corpora[0].Uses != 2 {
		t.Fatalf("closure: %+v", closure)
	}
	runs, err := PublishedRunBOMs(child)
	if err != nil {
		t.Fatal(err)
	}
	if len(runs) != 1 {
		t.Fatalf("published runs: %d", len(runs))
	}
	for _, run := range runs {
		if run.Kind != ExternalBOMKind || run.Parameters.ExternalTrainerParameters["optimizer"] != "custom" {
			t.Fatalf("lost external fields: %+v", run)
		}
	}
	if err := CheckClosure(child, &parent); err != nil {
		t.Fatal(err)
	}
	// Carry the lineage independently of the parent's managed directory.
	if err := os.RemoveAll(parent.Path); err != nil {
		t.Fatal(err)
	}
	holdsRuns(t, modelHistory(root, child, "run1"), parent, child)
	for _, value := range []any{child.Plan, child.Model, child.BOM, child.RunBOMs[0]} {
		data, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		target := reflect.New(reflect.TypeOf(value)).Interface()
		if err := json.Unmarshal(data, target); err != nil {
			t.Fatal(err)
		}
		roundtrip, err := json.Marshal(target)
		if err != nil || !bytes.Equal(data, roundtrip) {
			t.Fatalf("record changed: %v\n%s\n%s", err, data, roundtrip)
		}
	}
}

func TestExternalRecordTampering(t *testing.T) {
	for _, field := range []string{"architecture", "parameters", "schema", "kind", "execution", "shards"} {
		t.Run(field, func(t *testing.T) {
			root := t.TempDir()
			i := externalRecordFixture(t, root, "model", nil)
			path := filepath.Join(i.Path, "runs", runDirectoryName(i.Model.Runs[0]), "RUN-BOM.json")
			switch field {
			case "architecture":
				i.Model.Architecture.External.Values["custom_width"] = 99
				path = filepath.Join(i.Path, "MODEL.json")
				if err := writeJSONAtomic(path, i.Model); err != nil {
					t.Fatal(err)
				}
			case "parameters":
				i.RunBOMs[0].Parameters.ExternalTrainerParameters["optimizer"] = "other"
				if err := writeJSONAtomic(path, i.RunBOMs[0]); err != nil {
					t.Fatal(err)
				}
			case "schema":
				i.RunBOMs[0].Schema = 2
				if err := writeJSONAtomic(path, i.RunBOMs[0]); err != nil {
					t.Fatal(err)
				}
			case "kind":
				i.RunBOMs[0].Kind = "openwaldo-bom"
				if err := writeJSONAtomic(path, i.RunBOMs[0]); err != nil {
					t.Fatal(err)
				}
			case "execution":
				i.RunBOMs[0].Execution.External.Batch.AccumulationSteps = 2
				if err := writeJSONAtomic(path, i.RunBOMs[0]); err != nil {
					t.Fatal(err)
				}
			case "shards":
				artifacts := append(i.Runs[0].Observation.Artifacts, training.Artifact{Path: "artifacts/model-00001-of-00002.safetensors"})
				if err := validateExternalWeights(artifacts); err == nil {
					t.Fatal("accepted sharded weights")
				}
				return
			}
			if _, err := Inspect(root, "model"); err == nil {
				t.Fatal("accepted tampered record")
			}
		})
	}
}

func TestExternalBaseRefusalsBeforeSideEffects(t *testing.T) {
	root := t.TempDir()
	external := externalRecordFixture(t, root, "external", nil)
	native := Compose{Kind: "waldo-model-compose", Schema: 1, Architecture: testArchitecture(), Stages: []Stage{testStage("pretrain")}}
	native.Base = &ComposeBase{Model: "external"}
	if _, err := (Builder{Root: root}).ResolveCompose(context.Background(), "new", native, true); err == nil || !strings.Contains(err.Error(), "native compose") {
		t.Fatalf("native base: %v", err)
	}
	c, err := loadExternalFixture(t, externalComposeFixture)
	if err != nil {
		t.Fatal(err)
	}
	c.Base = &ComposeBase{Model: "external"}
	c.Trainer.Source.Commit = strings.Repeat("b", 40)
	if _, err := (Builder{Root: root}).ResolveCompose(context.Background(), "new", c, true); err == nil || !strings.Contains(err.Error(), "same trainer source") {
		t.Fatalf("trainer base: %v", err)
	}
	c.Trainer.Source = external.Plan.Trainer.Source
	c.Architecture.External.Values["custom_width"] = 99
	if _, err := (Builder{Root: root}).ResolveCompose(context.Background(), "new", c, true); err == nil || !strings.Contains(err.Error(), "same architecture hash") {
		t.Fatalf("architecture base: %v", err)
	}
	c.Architecture = external.Model.Architecture
	if _, err := (Builder{Root: root}).ResolveCompose(context.Background(), "new", c, true); err != nil {
		t.Fatalf("same-trainer base: %v", err)
	}
	if _, err := (Builder{Root: root}).mergeParents(ComposeBase{Merge: []ComposeMergeParent{{Model: "external"}, {Model: "other"}}}); err == nil || !strings.Contains(err.Error(), "does not support external") {
		t.Fatalf("merge: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, "new")); !os.IsNotExist(err) {
		t.Fatal("refusal created a model")
	}
	if _, err := os.Stat(filepath.Join(root, ".merges")); !os.IsNotExist(err) {
		t.Fatal("refusal created a merge")
	}
}

func TestExternalPlanPinsPortableFactsAndDetachesMaps(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	pinned, digest, err := PinExternalPlan(i.Plan)
	if err != nil {
		t.Fatal(err)
	}
	if digest != i.Model.ID {
		t.Fatal("pin changed canonical identity")
	}
	i.Plan.Architecture.External.Values["custom_width"] = 999
	i.Plan.Stages[0].Parameters.ExternalTrainerParameters["optimizer"] = "changed"
	if current, _ := hashJSON(pinned); current != digest {
		t.Fatal("caller changed a pinned plan")
	}
	for _, mutate := range []func(*Plan){
		func(p *Plan) { p.Trainer.Source.Commit = strings.Repeat("0", 40) },
		func(p *Plan) { p.Environment.LockSHA256 = strings.Repeat("0", 64) },
		func(p *Plan) {
			p.TrainerSchemas.ParametersDocument = `{"type":"object","title":"changed"}`
			p.TrainerSchemas.ParametersSHA256 = application.Digest([]byte(p.TrainerSchemas.ParametersDocument))
		},
		func(p *Plan) { p.Stages[0].Parameters.ExternalTrainerParameters["optimizer"] = "other" },
	} {
		data, _ := json.Marshal(pinned)
		var changed Plan
		if err := json.Unmarshal(data, &changed); err != nil {
			t.Fatal(err)
		}
		mutate(&changed)
		_, other, err := PinExternalPlan(changed)
		if err != nil {
			t.Fatal(err)
		}
		if other == digest {
			t.Fatal("portable fact did not change identity")
		}
	}
	run := i.RunBOMs[0]
	original, _ := hashJSON(run)
	run.Execution.External.Launcher = "torchrun"
	if changed, _ := hashJSON(run); changed == original {
		t.Fatal("run evidence did not change run identity")
	}
	if current, _ := hashJSON(pinned); current != digest {
		t.Fatal("host evidence changed plan")
	}
}

func TestExternalResumeRequiresExactImmutableEvidence(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	execution := i.RunBOMs[0].Execution
	if !sameExecution(execution, execution) {
		t.Fatal("identical execution refused")
	}
	changed := execution
	changed.WorldSize = 2
	if sameExecution(execution, changed) {
		t.Fatal("cross-world resume accepted")
	}
	changed = execution
	changed.Runtime = "/private/python; 3.12.3"
	if sameExecution(execution, changed) {
		t.Fatal("external resume normalized a different runtime")
	}
	p := i.RunBOMs[0].Parameters
	other := p
	other.Data.RepeatUntilSteps = !p.Data.RepeatUntilSteps
	if equivalentResumeParameters(p, other) {
		t.Fatal("external resume accepted a native token-source correction")
	}
	run := i.Runs[0]
	run.Attempts = []RunAttempt{{Ordinal: 1, Correction: "fixed-token-capacity-v1", EffectiveParameters: &other}}
	if err := validateAttemptCorrections(run, i.RunBOMs[0]); err == nil {
		t.Fatal("external attempt changed immutable parameters")
	}
}

func TestExternalEmptyParametersRoundTrip(t *testing.T) {
	text := strings.Replace(externalComposeFixture, "      external_trainer_parameters:\n        optimizer: custom\n        learning_rate: 0.002\n", "", 1)
	c, err := loadExternalFixture(t, text)
	if err != nil {
		t.Fatal(err)
	}
	for _, marshal := range []func(any) ([]byte, error){json.Marshal, yaml.Marshal} {
		data, err := marshal(c)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := loadExternalFixture(t, string(data)); err != nil {
			t.Fatal(err)
		}
	}
}

func TestExternalPublishedProvenanceCanonicalHash(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	data, _ := json.MarshalIndent(i.RunBOMs[0], "", "  ")
	run, err := decodePinnedRunBOM(data, i.Model.Runs[0].BOMSHA256)
	if err != nil {
		t.Fatal(err)
	}
	if run.Execution.External == nil || run.Parameters.ExternalTrainerParameters == nil {
		t.Fatal("pull normalization dropped external evidence")
	}
	if _, err := decodePinnedRunBOM(data, strings.Repeat("0", 64)); err == nil {
		t.Fatal("wrong provenance pin accepted")
	}
	data = bytes.Replace(data, []byte(`"optimizer": "custom"`), []byte(`"optimizer": "changed"`), 1)
	if _, err := decodePinnedRunBOM(data, i.Model.Runs[0].BOMSHA256); err == nil {
		t.Fatal("tampered provenance accepted")
	}
}

// Export relies on this: only a complete, non-simulated run with weights can be
// the current run of a model BOM, and Inspect refuses a BOM that differs.
func TestModelBOMCurrentRunRequiresCompleteWeights(t *testing.T) {
	weights := []training.Artifact{{Path: "artifacts/model.safetensors", SHA256: strings.Repeat("a", 64), Bytes: 1}}
	for name, pin := range map[string]RunPin{
		"failed":     {ID: "r", Stage: "s", Ordinal: 1, State: RunFailed, Artifacts: weights},
		"simulated":  {ID: "r", Stage: "s", Ordinal: 1, State: RunComplete, Simulated: true, Artifacts: weights},
		"no weights": {ID: "r", Stage: "s", Ordinal: 1, State: RunComplete},
	} {
		if bom := modelBOM(ModelRecord{Runs: []RunPin{pin}}); bom.CurrentRunID != "" {
			t.Fatalf("%s run became current: %q", name, bom.CurrentRunID)
		}
	}
	pin := RunPin{ID: "r", Stage: "s", Ordinal: 1, State: RunComplete, Artifacts: weights}
	if bom := modelBOM(ModelRecord{Runs: []RunPin{pin}}); bom.CurrentRunID != "r" {
		t.Fatalf("complete run not current: %q", bom.CurrentRunID)
	}
}
