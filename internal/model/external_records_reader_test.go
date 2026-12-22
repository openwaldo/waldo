// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/trainerapp"
	"github.com/openwaldo/waldo/internal/training"
)

// cloneRecord copies a lifecycle record through its own JSON decoder, so
// opaque maps are detached from the fixture.
func cloneRecord[T any](t *testing.T, value T) T {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	var copied T
	if err := json.Unmarshal(data, &copied); err != nil {
		t.Fatal(err)
	}
	return copied
}

// wantError fails unless err is non-nil and names the reason; a refusal for
// another reason would hide a missing check.
func wantError(t *testing.T, err error, reason string) {
	t.Helper()
	if err == nil || !strings.Contains(err.Error(), reason) {
		t.Fatalf("error = %v, want %q", err, reason)
	}
}

func relabel(t *testing.T, value any, kind string) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		t.Fatal(err)
	}
	fields["kind"], _ = json.Marshal(kind)
	data, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func withField(t *testing.T, value any, key string, field any) []byte {
	t.Helper()
	data, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		t.Fatal(err)
	}
	fields[key], _ = json.Marshal(field)
	data, err = json.Marshal(fields)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// Lineage, closure and provenance reads dispatch through decodeLifecycleRecord.
// A record must decode as exactly one kind: mixed or unknown records never
// become partial native records.
func TestLifecycleReadersRefuseMixedAndUnknownRecords(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	run := i.RunBOMs[0]
	nativeRun := cloneRecord(t, run)
	nativeRun.Execution.External = nil
	executionOnly := cloneRecord(t, run)
	executionOnly.Parameters.ExternalTrainerParameters = nil

	for name, check := range map[string]struct {
		data   []byte
		target any
		reason string
	}{
		"native plan with trainer":       {relabel(t, i.Plan, "waldo-model-plan"), &Plan{}, "unsupported plan kind"},
		"unknown plan kind":              {relabel(t, Plan{Kind: "waldo-model-plan", Schema: 1}, "waldo-model-plan-v9"), &Plan{}, "unsupported plan kind"},
		"native run with execution":      {relabel(t, run, "openwaldo-bom"), &RunBOM{}, "unsupported run BOM kind"},
		"native run with parameters":     {relabel(t, nativeRun, "openwaldo-bom"), &RunBOM{}, "unsupported run BOM kind"},
		"native run with only execution": {relabel(t, executionOnly, "openwaldo-bom"), &RunBOM{}, "unsupported run BOM kind"},
		"unknown run kind":               {relabel(t, RunBOM{Schema: 1, Subject: "training-run"}, "openwaldo-bom-v9"), &RunBOM{}, "unsupported run BOM kind"},
		"external model BOM schema two":  {withField(t, i.BOM, "schema", 2), &ModelBOM{}, "unsupported model BOM kind"},
		"external plan unknown field":    {withField(t, i.Plan, "surprise", true), &Plan{}, "unknown field"},
		"external run unknown field":     {withField(t, run, "surprise", true), &RunBOM{}, "unknown field"},
		"external BOM unknown field":     {withField(t, i.BOM, "surprise", true), &ModelBOM{}, "unknown field"},
		"external model unknown field":   {withField(t, i.Model, "surprise", true), &ModelRecord{}, "unknown field"},
	} {
		t.Run(name, func(t *testing.T) {
			wantError(t, decodeLifecycleRecord(check.data, check.target), check.reason)
		})
	}

	// An external plan read from a lineage file is validated, not just decoded.
	plan := cloneRecord(t, i.Plan)
	plan.Output = "pickle"
	data, _ := json.Marshal(plan)
	wantError(t, decodeLifecycleRecord(data, &Plan{}), "output profile")

	// So is an external run BOM.
	invalid := cloneRecord(t, run)
	invalid.Execution.Runtime = "/opt/python 3.12.3"
	data, _ = json.Marshal(invalid)
	wantError(t, decodeLifecycleRecord(data, &RunBOM{}), "machine paths")

	// Native records with the same shapes still decode.
	for _, value := range []struct {
		value  any
		target any
	}{{Plan{Kind: "waldo-model-plan", Schema: 1}, &Plan{}}, {RunBOM{Kind: "openwaldo-bom", Schema: 1, Subject: "training-run"}, &RunBOM{}}} {
		data, _ := json.Marshal(value.value)
		if err := decodeLifecycleRecord(data, value.target); err != nil {
			t.Fatalf("native %T refused: %v", value.value, err)
		}
	}
}

// An external model BOM carried in lineage or a release must publish exactly
// one verified model.safetensors for every completed, non-simulated run.
func TestExternalModelBOMRequiresOneWeightsFilePerCompletedRun(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	decode := func(bom ModelBOM) error {
		data, err := json.Marshal(bom)
		if err != nil {
			t.Fatal(err)
		}
		return decodeLifecycleRecord(data, &ModelBOM{})
	}
	if err := decode(i.BOM); err != nil {
		t.Fatalf("valid external model BOM refused: %v", err)
	}
	bom := cloneRecord(t, i.BOM)
	bom.Runs[0].Artifacts = nil
	wantError(t, decode(bom), "exactly one model.safetensors")
	bom.Runs[0].State = RunInterrupted
	if err := decode(bom); err != nil {
		t.Fatalf("incomplete run must not require weights: %v", err)
	}
}

func TestExternalRunValidationReasons(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	if err := validateExternalRunPlan(i.RunBOMs[0], i.Plan); err != nil {
		t.Fatalf("fixture run refused: %v", err)
	}
	rehash := func(b *RunBOM) {
		b.ExternalTrainerParametersSHA256, _ = hashJSON(b.Parameters.ExternalTrainerParameters)
	}
	for name, test := range map[string]struct {
		change func(*RunBOM, *Plan)
		reason string
	}{
		"native kind":           {func(b *RunBOM, _ *Plan) { b.Kind = "openwaldo-bom" }, "incomplete external run BOM"},
		"parameters hash":       {func(b *RunBOM, _ *Plan) { b.ExternalTrainerParametersSHA256 = strings.Repeat("0", 64) }, "parameters hash mismatch"},
		"built-in optimizer":    {func(b *RunBOM, _ *Plan) { b.Parameters.Optimizer.Name = "adamw" }, "built-in trainer settings"},
		"built-in compile":      {func(b *RunBOM, _ *Plan) { b.Parameters.Compile = true }, "built-in trainer settings"},
		"activation checkpoint": {func(b *RunBOM, _ *Plan) { b.Parameters.ActivationCheckpointing = true }, "built-in trainer settings"},
		"runtime path":          {func(b *RunBOM, _ *Plan) { b.Execution.Runtime = "/opt/python/bin/python 3.12.3" }, "machine paths"},
		"batch decomposition":   {func(b *RunBOM, _ *Plan) { b.Execution.External.Batch.AccumulationSteps = 2 }, "batch decomposition"},
		"corpus":                {func(b *RunBOM, _ *Plan) { b.CorpusBOMSHA256 = strings.Repeat("e", 64) }, "does not match its plan stage"},
		"objective":             {func(b *RunBOM, _ *Plan) { b.Objective = "assistant-response-modeling" }, "does not match its plan stage"},
		"stage type":            {func(b *RunBOM, _ *Plan) { b.StageType = "fine-tuning" }, "does not match its plan stage"},
		"conversation":          {func(b *RunBOM, _ *Plan) { b.Conversation.Template = "chatml" }, "does not match its plan stage"},
		"plan parameters pin": {func(_ *RunBOM, p *Plan) {
			p.Stages[0].ExternalTrainerParametersSHA256 = strings.Repeat("f", 64)
		}, "does not match its plan stage"},
		"trainer parameters": {func(b *RunBOM, _ *Plan) {
			b.Parameters.ExternalTrainerParameters["learning_rate"] = 0.5
			rehash(b)
		}, "does not match its plan stage"},
		"data parameters": {func(b *RunBOM, _ *Plan) { b.Parameters.Seed++ }, "data parameters do not match"},
		"missing stage":   {func(b *RunBOM, _ *Plan) { b.Stage = "other" }, "no matching plan stage"},
	} {
		t.Run(name, func(t *testing.T) {
			run, plan := cloneRecord(t, i.RunBOMs[0]), cloneRecord(t, i.Plan)
			test.change(&run, &plan)
			wantError(t, validateExternalRunPlan(run, plan), test.reason)
		})
	}
}

func TestExternalWeightsInventory(t *testing.T) {
	weights := training.Artifact{Path: "artifacts/model.safetensors"}
	checkpoint := training.Artifact{Path: "artifacts/checkpoints/step-1/model.safetensors"}
	if err := validateExternalWeights([]training.Artifact{weights, checkpoint, {Path: "artifacts/config.json"}}); err != nil {
		t.Fatalf("private checkpoint weights counted as published: %v", err)
	}
	wantError(t, validateExternalWeights([]training.Artifact{{Path: "artifacts/other.safetensors"}}), "one model.safetensors")
	wantError(t, validateExternalWeights([]training.Artifact{{Path: "artifacts/config.json"}}), "exactly one model.safetensors")
	wantError(t, validateExternalWeights(nil), "exactly one model.safetensors")
}

func validTokenizerIdentity(t *testing.T, plan Plan) *TokenizerIdentity {
	t.Helper()
	configuration := map[string]any{}
	hash, _ := hashJSON(configuration)
	return &TokenizerIdentity{Source: *plan.Trainer, Configuration: configuration, ConfigurationSHA256: hash, SchemaSHA256: strings.Repeat("a", 64),
		Name: "tiny", VocabularySize: 16, SpecialTokens: map[string]int64{"pad": 0, "bos": 1, "eos": 2}, Deterministic: true}
}

func TestExternalPlanValidationReasons(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	withTokenizer := cloneRecord(t, i.Plan)
	withTokenizer.Tokenizer = validTokenizerIdentity(t, withTokenizer)
	if err := validateExternalPlan(withTokenizer); err != nil {
		t.Fatalf("valid tokenizer plan refused: %v", err)
	}
	restrictive := `{"type":"object","required":["hidden_layers"]}`
	for name, test := range map[string]struct {
		change func(*Plan)
		reason string
	}{
		"native kind":       {func(p *Plan) { p.Kind = "waldo-model-plan" }, "incomplete external model plan"},
		"output":            {func(p *Plan) { p.Output = "gguf" }, "invalid external output profile"},
		"origin":            {func(p *Plan) { p.OriginBOMSHA256 = strings.Repeat("a", 64) }, "origin base"},
		"architecture hash": {func(p *Plan) { p.ArchitectureSHA256 = strings.Repeat("a", 64) }, "architecture hash mismatch"},
		"parameters hash":   {func(p *Plan) { p.Stages[0].ExternalTrainerParametersSHA256 = strings.Repeat("a", 64) }, "parameters hash mismatch"},
		"schema hash":       {func(p *Plan) { p.TrainerSchemas.ParametersSHA256 = strings.Repeat("a", 64) }, "pinned schema hash mismatch"},
		"architecture schema hash": {func(p *Plan) {
			p.TrainerSchemas.ArchitectureSHA256 = strings.Repeat("a", 64)
		}, "pinned schema hash mismatch"},
		"architecture schema": {func(p *Plan) {
			p.TrainerSchemas.ArchitectureDocument = restrictive
			p.TrainerSchemas.ArchitectureSHA256 = application.Digest([]byte(restrictive))
		}, "external architecture"},
		"objective": {func(p *Plan) { p.Stages[0].Objective = "preference-optimization" }, "unsupported external stage objective"},
		"duplicate stage": {func(p *Plan) {
			p.Stages = append(p.Stages, p.Stages[0])
		}, "invalid external plan stage"},
		"nondeterministic tokenizer": {func(p *Plan) {
			p.Tokenizer = validTokenizerIdentity(t, *p)
			p.Tokenizer.Deterministic = false
		}, "invalid tokenizer identity"},
	} {
		t.Run(name, func(t *testing.T) {
			plan := cloneRecord(t, i.Plan)
			test.change(&plan)
			wantError(t, validateExternalPlan(plan), test.reason)
		})
	}
}

func TestExternalComposeRefusalReasons(t *testing.T) {
	c, err := loadExternalFixture(t, externalComposeFixture)
	if err != nil {
		t.Fatal(err)
	}
	merge := c
	merge.Base = &ComposeBase{Merge: []ComposeMergeParent{{Model: "one"}, {Model: "two"}}}
	wantError(t, merge.validateApplications(), "base.merge")
	join := c
	join.Join = &RawYAML{}
	wantError(t, join.validateApplications(), "model join does not support external")
}

// The lineage walk must refuse an external run BOM that disagrees with, or
// has no, plan, and must not read a relabelled run through the native decoder.
func TestLineageRefusesExternalRunsItCannotValidate(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	walkRun := func(plan *Plan, run any) *lineageWalk {
		t.Helper()
		walk := newLineageWalk(newLineageIndex("", nil))
		if plan != nil {
			if _, err := walk.index.addRecord(*plan); err != nil {
				t.Fatal(err)
			}
		}
		data, err := json.Marshal(run)
		if err != nil {
			t.Fatal(err)
		}
		digest := sha256Hex(data)
		walk.index.docs[digest] = data
		walk.madeBy(digest, "weights")
		return walk
	}
	valid := walkRun(&i.Plan, i.RunBOMs[0])
	if len(valid.gaps) != 0 || len(valid.runs) != 1 {
		t.Fatalf("valid external run: gaps %v runs %d", valid.sortedGaps(), len(valid.runs))
	}
	changed := cloneRecord(t, i.RunBOMs[0])
	changed.StageType = "fine-tuning"
	missingPlan := cloneRecord(t, i.RunBOMs[0])
	missingPlan.ModelID = strings.Repeat("9", 64)
	var relabelled map[string]any
	_ = json.Unmarshal(relabel(t, i.RunBOMs[0], "openwaldo-bom"), &relabelled)
	for name, run := range map[string]any{"disagrees with plan": changed, "missing plan": missingPlan, "relabelled native": relabelled} {
		t.Run(name, func(t *testing.T) {
			walk := walkRun(&i.Plan, run)
			if len(walk.runs) != 0 || len(walk.gaps) == 0 {
				t.Fatalf("accepted %s: runs %d gaps %v", name, len(walk.runs), walk.sortedGaps())
			}
		})
	}
}

func TestExternalCheckHistoryRefusesMalformedClosure(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "fixture", nil)
	if err := CheckHistory(i); err != nil {
		t.Fatalf("absent closure: %v", err)
	}
	if err := os.WriteFile(filepath.Join(i.Path, ClosureFile), []byte(`{"corpora":`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckHistory(i); err == nil {
		t.Fatal("malformed external closure accepted")
	}
}

func TestExternalRecoveryRequiresACheckpoint(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	i.Runs[0].State = RunInterrupted
	i.Runs[0].External = &ExternalProgress{}
	if HasRecoverableCheckpointFailure(i) {
		t.Fatal("interrupted external run without a checkpoint is recoverable")
	}
	i.Runs[0].External.Checkpoints = []trainerapp.CheckpointReference{{}}
	if !HasRecoverableCheckpointFailure(i) {
		t.Fatal("interrupted external run with a checkpoint is not recoverable")
	}
}

// A Hugging Face pull of an external release checks the release envelope and
// each inventory path before it downloads the file that path names.
func TestPullRefusesUnsafeExternalReleaseBeforeDownload(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	model, _ := json.Marshal(i.Model)
	release := func(change func(map[string]any)) []byte {
		value := map[string]any{"kind": "openwaldo-bom", "schema": 1, "subject": "model-release", "format": "huggingface",
			"artifacts": []map[string]any{{"path": "config.json", "sha256": strings.Repeat("a", 64), "bytes": 2}}}
		change(value)
		data, _ := json.Marshal(value)
		return data
	}
	for name, test := range map[string]struct {
		bom    []byte
		reason string
	}{
		"external kind": {release(func(v map[string]any) { v["kind"] = "openwaldo-external-bom" }), "unsupported external release"},
		"format":        {release(func(v map[string]any) { v["format"] = "waldo" }), "unsupported external release"},
		"subject":       {release(func(v map[string]any) { v["subject"] = "model" }), "unsupported external release"},
		"schema":        {release(func(v map[string]any) { v["schema"] = 2 }), "unsupported external release"},
		"escape":        {release(func(v map[string]any) { v["artifacts"] = []map[string]any{{"path": "../escape"}} }), "invalid external release inventory"},
		"absolute":      {release(func(v map[string]any) { v["artifacts"] = []map[string]any{{"path": "/etc/passwd"}} }), "invalid external release inventory"},
		"duplicate": {release(func(v map[string]any) {
			v["artifacts"] = []map[string]any{{"path": "a", "bytes": 2}, {"path": "a", "bytes": 2}}
		}), "invalid external release inventory"},
		"overwrite BOM": {release(func(v map[string]any) { v["artifacts"] = []map[string]any{{"path": "BOM.json"}} }), "invalid external release inventory"},
	} {
		t.Run(name, func(t *testing.T) {
			isolateHuggingFaceToken(t)
			files := map[string][]byte{"MODEL.json": model, "BOM.json": test.bom, "a": []byte("{}")}
			var requested []string
			transport := huggingFaceTransport(t, files, strings.Repeat("a", 40))
			client := &http.Client{Transport: roundTripFunc(func(request *http.Request) (*http.Response, error) {
				requested = append(requested, request.URL.Path)
				return transport.RoundTrip(request)
			})}
			root := t.TempDir()
			_, err := (Puller{Root: root, Endpoint: "https://hub.test", Client: client}).Pull(context.Background(), "pulled", "huggingface://org/tiny")
			wantError(t, err, test.reason)
			for _, path := range requested {
				// Only the first copy of a duplicate is fetched before the refusal.
				if !strings.HasSuffix(path, "/MODEL.json") && !strings.HasSuffix(path, "/BOM.json") && !strings.HasSuffix(path, "/a") && !strings.Contains(path, "/api/models/") {
					t.Fatalf("downloaded %s before checking the release", path)
				}
			}
			if _, err := os.Stat(filepath.Join(root, "pulled")); !os.IsNotExist(err) {
				t.Fatal("refused pull created a model")
			}
		})
	}
}

// rewriteExternalRecords rewrites a fixture's records after change, re-pinning
// every hash so that only the semantic check under test can refuse them.
func rewriteExternalRecords(t *testing.T, i Inspection, change func(*Plan, *RunBOM, *RunRecord)) error {
	t.Helper()
	plan, bom, run, record := cloneRecord(t, i.Plan), cloneRecord(t, i.RunBOMs[0]), cloneRecord(t, i.Runs[0]), cloneRecord(t, i.Model)
	change(&plan, &bom, &run)
	planHash, err := hashJSON(plan)
	if err != nil {
		t.Fatal(err)
	}
	record.ID, record.PlanSHA256, bom.ModelID = planHash, planHash, planHash
	bomHash, err := hashJSON(bom)
	if err != nil {
		t.Fatal(err)
	}
	observationHash, err := hashJSON(run.Observation)
	if err != nil {
		t.Fatal(err)
	}
	run.BOMSHA256 = bomHash
	record.Runs[0].BOMSHA256, record.Runs[0].ObservationSHA256, record.Runs[0].Artifacts = bomHash, observationHash, run.Observation.Artifacts
	directory := filepath.Join(i.Path, "runs", runDirectoryName(record.Runs[0]))
	for file, value := range map[string]any{"PLAN.json": plan, "MODEL.json": record, "MODEL-BOM.json": modelBOM(record), filepath.Join(directory, "RUN.json"): run, filepath.Join(directory, "RUN-BOM.json"): bom} {
		if !filepath.IsAbs(file) {
			file = filepath.Join(i.Path, file)
		}
		if err := writeJSONAtomic(file, value); err != nil {
			t.Fatal(err)
		}
	}
	_, err = Inspect("", i.Path)
	return err
}

// Hash pins alone do not make a record valid: Inspect also validates the
// external plan, the run against its plan stage and the published weights.
func TestInspectValidatesRepinnedExternalRecords(t *testing.T) {
	if err := rewriteExternalRecords(t, externalRecordFixture(t, t.TempDir(), "model", nil), func(*Plan, *RunBOM, *RunRecord) {}); err != nil {
		t.Fatalf("re-pinned fixture refused: %v", err)
	}
	for name, test := range map[string]struct {
		change func(*Plan, *RunBOM, *RunRecord)
		reason string
	}{
		"plan output":    {func(p *Plan, _ *RunBOM, _ *RunRecord) { p.Output = "gguf" }, "invalid external output profile"},
		"run stage type": {func(_ *Plan, b *RunBOM, _ *RunRecord) { b.StageType = "fine-tuning" }, "does not match its plan stage"},
		"second weights file": {func(_ *Plan, _ *RunBOM, r *RunRecord) {
			extra := r.Observation.Artifacts[0]
			extra.Path = "artifacts/extra.safetensors"
			r.Observation.Artifacts = append(r.Observation.Artifacts, extra)
		}, "one model.safetensors"},
	} {
		t.Run(name, func(t *testing.T) {
			i := externalRecordFixture(t, t.TempDir(), "model", nil)
			if name == "second weights file" {
				source := filepath.Join(i.Path, "runs", runDirectoryName(i.Model.Runs[0]), "artifacts")
				data, err := os.ReadFile(filepath.Join(source, "model.safetensors"))
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(source, "extra.safetensors"), data, 0o644); err != nil {
					t.Fatal(err)
				}
			}
			wantError(t, rewriteExternalRecords(t, i, test.change), test.reason)
		})
	}
}

// Published provenance and pulled run BOMs are decoded through the same
// dispatch as managed records, after their canonical hash pin is checked.
func TestPinnedRunBOMValidatesKindAndCorpus(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	pinned := func(t *testing.T, data []byte) error {
		t.Helper()
		var projection RunBOM
		if err := json.Unmarshal(data, &projection); err != nil {
			t.Fatal(err)
		}
		digest, err := hashJSON(projection)
		if err != nil {
			t.Fatal(err)
		}
		_, err = decodePinnedRunBOM(data, digest)
		return err
	}
	wantError(t, pinned(t, relabel(t, i.RunBOMs[0], "openwaldo-bom")), "unsupported run BOM kind")
	run := cloneRecord(t, i.RunBOMs[0])
	run.CorpusBOMSHA256 = strings.Repeat("e", 64)
	data, _ := json.Marshal(run)
	wantError(t, pinned(t, data), "corpus BOM")
}

func TestExternalAttemptsCannotCarryEffectiveParameters(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	run := i.Runs[0]
	parameters := i.RunBOMs[0].Parameters
	run.Attempts = []RunAttempt{{Ordinal: 1, EffectiveParameters: &parameters}}
	wantError(t, validateAttemptCorrections(run, i.RunBOMs[0]), "external resume requires the immutable run parameters")
	run.Attempts = []RunAttempt{{Ordinal: 1}}
	if err := validateAttemptCorrections(run, i.RunBOMs[0]); err != nil {
		t.Fatalf("plain external attempt refused: %v", err)
	}
}

// A lineage file may carry a model BOM claim that isn't a valid external
// record; the parent walk must ignore it rather than trust its weights.
func TestLineageIgnoresInvalidExternalModelBOMClaims(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "model", nil)
	walk := newLineageWalk(newLineageIndex("", nil))
	if _, err := walk.index.addRecord(i.Plan); err != nil {
		t.Fatal(err)
	}
	runDigest, err := walk.index.addRecord(i.RunBOMs[0])
	if err != nil || runDigest != i.Model.Runs[0].BOMSHA256 {
		t.Fatalf("run digest %s: %v", runDigest, err)
	}
	weights, ok := bomRunWeights(i.BOM.Runs[0])
	if !ok {
		t.Fatal("fixture BOM has no weights")
	}
	bad := cloneRecord(t, i.BOM)
	bad.Schema = 2
	bad.Runs[0].Artifacts[0].SHA256 = strings.Repeat("e", 64)
	if _, ok := bomRunWeights(bad.Runs[0]); !ok {
		t.Fatal("bad claim lost its weights role")
	}
	badDigest, err := walk.index.addRecord(bad)
	if err != nil {
		t.Fatal(err)
	}
	walk.index.claims[i.Model.ID] = []string{badDigest}
	walk.parent(ModelParent{Model: "model", ModelID: i.Model.ID, RunID: "run1", RunBOMSHA256: runDigest, Artifact: training.Artifact{Path: "base/model.safetensors", SHA256: weights}})
	if len(walk.gaps) != 0 || len(walk.runs) != 1 {
		t.Fatalf("invalid claim changed the parent walk: gaps %v runs %d", walk.sortedGaps(), len(walk.runs))
	}
}

func TestInspectRefusesNativePlanWithExternalFields(t *testing.T) {
	for _, field := range []string{"trainer", "environment", "tokenizer"} {
		t.Run(field, func(t *testing.T) {
			root := t.TempDir()
			i, err := (Builder{Root: root}).Initialize("native", testArchitecture())
			if err != nil {
				t.Fatal(err)
			}
			raw := withField(t, i.Plan, field, map[string]any{})
			var plan Plan
			if err := json.Unmarshal(raw, &plan); err != nil {
				t.Fatal(err)
			}
			hash, err := hashJSON(plan)
			if err != nil {
				t.Fatal(err)
			}
			i.Model.ID, i.Model.PlanSHA256 = hash, hash
			i.BOM.ModelID, i.BOM.PlanSHA256 = hash, hash
			for name, value := range map[string]any{"PLAN.json": plan, "MODEL.json": i.Model, "MODEL-BOM.json": i.BOM} {
				if err := writeJSONAtomic(filepath.Join(i.Path, name), value); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := Inspect(root, "native"); err == nil || !strings.Contains(err.Error(), "unsupported plan kind") {
				t.Fatalf("Inspect accepted mixed plan: %v", err)
			}
			if err := decodeLifecycleRecord(raw, &Plan{}); err == nil {
				t.Fatal("lifecycle reader accepted mixed plan")
			}
		})
	}
}

// Inspect's native-plan check also names Architecture.External. That term
// cannot fire from disk: only the external plan kind decodes external
// architecture values, so a native-kind plan always has External == nil.
func TestNativePlanKindNeverDecodesExternalArchitecture(t *testing.T) {
	var plan Plan
	if err := json.Unmarshal([]byte(`{"kind":"waldo-model-plan","schema":1,"architecture":{"model_type":"fixture","vocabulary_size":259}}`), &plan); err != nil {
		t.Fatal(err)
	}
	if plan.Architecture.External != nil {
		t.Fatalf("native plan decoded external architecture %+v", plan.Architecture.External)
	}
	if err := json.Unmarshal([]byte(`{"kind":"`+ExternalPlanKind+`","schema":1,"architecture":{"model_type":"fixture"}}`), &plan); err != nil {
		t.Fatal(err)
	}
	if plan.Architecture.External == nil || plan.Architecture.External.Values["model_type"] != "fixture" {
		t.Fatalf("external plan lost its architecture: %+v", plan.Architecture)
	}
}
