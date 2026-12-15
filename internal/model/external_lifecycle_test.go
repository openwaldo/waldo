// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/testpython"
	"github.com/openwaldo/waldo/internal/tokenizer"
	"github.com/openwaldo/waldo/internal/training"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func externalLifecycleFixture(t *testing.T) (Builder, Compose, PreparedStage) {
	t.Helper()
	python := testpython.Require(t)
	root := t.TempDir()
	sourceDir := filepath.Join(root, "source")
	env := filepath.Join(root, "env")
	for _, d := range []string{sourceDir, filepath.Join(env, "bin")} {
		if err := os.MkdirAll(d, 0755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Symlink(python.Path, filepath.Join(env, "bin", "python")); err != nil {
		t.Fatal(err)
	}
	code, err := os.ReadFile("testdata/external.py")
	if err != nil {
		t.Fatal(err)
	}
	for name, raw := range map[string][]byte{"app.py": code, "pylock.toml": []byte("fixture"), "architecture.json": []byte(`{"type":"object"}`), "parameters.json": []byte(`{"type":"object","properties":{"rate":{"type":"number","minimum":0}},"additionalProperties":false}`)} {
		if err = os.WriteFile(filepath.Join(sourceDir, name), raw, 0444); err != nil {
			t.Fatal(err)
		}
	}
	if err = os.Chmod(sourceDir, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.Chmod(sourceDir, 0755) })
	source := application.Source{Repository: "https://example.com/trainer.git", Commit: strings.Repeat("a", 40), Path: "."}
	manifest := application.Manifest{Kind: "waldo-trainer", Schema: 1, Protocol: 1, Name: "fixture", Entrypoint: application.Entrypoint{Module: "app"}, Commands: application.Commands{Resolve: "resolve", Train: "train", Evaluate: "evaluate"}, Schemas: application.Schemas{Architecture: "architecture.json", Parameters: "parameters.json"}, Output: "safetensors", LaunchProfiles: []string{"single-process"}, Objectives: []string{"causal-language-modeling"}, Environments: map[string]application.Environment{"cpu": {Kind: "python-lock", Lock: "pylock.toml", Python: python.Version}}}
	resolved := application.ResolvedSource{Source: source, Tree: strings.Repeat("b", 40), ManifestSHA256: strings.Repeat("c", 64), Directory: sourceDir, Manifest: manifest}
	builder := Builder{Root: filepath.Join(root, "models"), External: ExternalOptions{ResolveSource: func(context.Context, string, application.Source, string, string) (application.ResolvedSource, error) {
		return resolved, nil
	}, EnsureEnvironment: func(context.Context, application.ResolvedSource, string, string, string) (pythonenv.Result, error) {
		return pythonenv.Result{Identity: pythonenv.Identity{Name: "cpu", Kind: "python-lock", LockSHA256: application.Digest([]byte("fixture")), InterpreterVersion: python.Version}, Run: pythonenv.RunEvidence{CachePath: env}}, nil
	}}}
	every := int64(1)
	seed := uint64(17)
	stage := Stage{Name: "pretrain", Type: "pre-training", Objective: "causal-language-modeling", Corpora: []CorpusSelection{{Path: "example"}}, external: true, Parameters: training.Parameters{Tokens: 128, BatchSize: 2, SequenceLength: 32, Seed: 7, EvaluationSeed: &seed, CheckpointEvery: &every, EvaluateEvery: &every, ArtifactSelection: "final", ExternalTrainerParameters: map[string]any{}}}
	c := Compose{Kind: "waldo-model-compose", Schema: 1, Trainer: &TrainerApplication{Source: source, Environment: "cpu"}, Architecture: Architecture{External: &ExternalArchitecture{Values: map[string]any{"model_type": "fixture", "vocabulary_size": 259, "tokenizer": map[string]any{"name": "byte", "revision": training.ByteTokenizerRevision}}}}, Stages: []Stage{stage}}
	p := preparedFixture(t, stage)
	for i := range p.Inputs {
		p.Inputs[i].Corpus = "example"
	}
	return builder, c, p
}
func TestExternalLifecycleAndBase(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	ctx := context.Background()
	trained, err := b.Compose(ctx, "parent", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	if len(trained.Runs) != 1 || trained.Runs[0].State != RunComplete || trained.RunBOMs[0].EvaluationSet.Seed != 17 || trained.Runs[0].Observation.SelectedCheckpoint.Step != 2 {
		t.Fatalf("unexpected run: %+v", trained.Runs)
	}
	result, err := b.Evaluate(ctx, "parent", p)
	if err != nil {
		t.Fatal(err)
	}
	if result.Loss != 1 || result.Set != *trained.RunBOMs[0].EvaluationSet {
		t.Fatalf("evaluation mismatch: %+v", result)
	}
	c.Base = &ComposeBase{Model: "parent"}
	child, err := b.Compose(ctx, "child", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	if child.Model.Parent == nil || child.Model.Parent.RunID != trained.Runs[0].ID || child.RunBOMs[0].Initialization == nil {
		t.Fatal("missing parent initialization")
	}
	closure, e := ModelClosure(child)
	if e != nil || !closure.Complete || len(closure.Corpora) != 1 || closure.Corpora[0].Uses != 2 {
		t.Fatalf("closure: %+v %v", closure, e)
	}
	records, e := ProvenanceRecords(child)
	if e != nil || len(records) != 1 {
		t.Fatalf("provenance: %v %v", records, e)
	}
	if _, err = os.Stat(filepath.Join(child.Path, "LINEAGE.json")); err != nil {
		t.Fatal(err)
	}
}

func TestExternalLifecycleResume(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	checkExternalResume(t, b, c, p)
}
func TestExternalTokenizerResume(t *testing.T) {
	b, c, p := tokenizerLifecycleFixture(t, false, false)
	checkExternalResume(t, b, c, p)
}
func checkExternalResume(t *testing.T, b Builder, c Compose, p PreparedStage) {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.Progress = func(progress Progress) {
		if progress.Training != nil && progress.Training.Kind == "checkpoint" {
			cancel()
		}
	}
	_, err := b.Compose(ctx, "resumed", c, []PreparedStage{p})
	if err == nil {
		t.Fatal("expected interruption")
	}
	interrupted, err := Inspect(b.Root, "resumed")
	if err != nil {
		t.Fatal(err)
	}
	if !HasRecoverableCheckpointFailure(interrupted) {
		t.Fatalf("not recoverable: %+v", interrupted.Runs)
	}
	b.Progress = nil
	resumed, err := b.Compose(context.Background(), "resumed", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	control, err := b.Compose(context.Background(), "control", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	if resumed.Runs[0].ID != interrupted.Runs[0].ID || resumed.Runs[0].BOMSHA256 != interrupted.Runs[0].BOMSHA256 || len(resumed.Runs[0].Attempts) != 2 {
		t.Fatal("resume changed immutable run")
	}
	if resumed.Runs[0].Observation.Artifacts[0].SHA256 != control.Runs[0].Observation.Artifacts[0].SHA256 {
		t.Fatal("resumed weights differ from control")
	}
}

func TestExternalSchemaValidationBeforeExecution(t *testing.T) {
	b, c, _ := externalLifecycleFixture(t)
	b.External.EnsureEnvironment = func(context.Context, application.ResolvedSource, string, string, string) (pythonenv.Result, error) {
		t.Fatal("schema validation attempted environment execution")
		return pythonenv.Result{}, nil
	}
	if err := b.CheckExternalCompose(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	c.Stages[0].Parameters.ExternalTrainerParameters["unsupported"] = 1
	if err := b.CheckExternalCompose(context.Background(), c); err == nil {
		t.Fatal("unsupported trainer parameters accepted")
	}
}

func TestExternalResumeWithInitialization(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	if _, err := b.Compose(context.Background(), "base", c, []PreparedStage{p}); err != nil {
		t.Fatal(err)
	}
	c.Base = &ComposeBase{Model: "base"}
	second := p
	second.Stage.Name = "second"
	c.Stages = append(c.Stages, second.Stage)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b.Progress = func(p Progress) {
		if p.Stage == "second" && p.Training != nil && p.Training.Kind == "checkpoint" {
			cancel()
		}
	}
	if _, err := b.Compose(ctx, "resumed", c, []PreparedStage{p, second}); err == nil {
		t.Fatal("expected interruption")
	}
	b.Progress = nil
	resumed, err := b.Compose(context.Background(), "resumed", c, []PreparedStage{p, second})
	if err != nil {
		t.Fatal(err)
	}
	control, err := b.Compose(context.Background(), "control", c, []PreparedStage{p, second})
	if err != nil {
		t.Fatal(err)
	}
	if len(resumed.Runs) != 2 || len(resumed.Runs[1].Attempts) != 2 || resumed.Runs[1].Observation.Artifacts[0].SHA256 != control.Runs[1].Observation.Artifacts[0].SHA256 {
		t.Fatal("initialized resume differs")
	}
}

func tokenizerLifecycleFixture(t *testing.T, separate bool, broken bool) (Builder, Compose, PreparedStage) {
	b, c, p := externalLifecycleFixture(t)
	resolve := b.External.ResolveSource
	trainer, err := resolve(context.Background(), "", c.Trainer.Source, "waldo-trainer", "cpu")
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	code := `import sys,json
for line in sys.stdin:
 r=json.loads(line)
 o={"kind":r["kind"],"protocol":1,"id":r["id"]}
 if r["kind"]=="serve": o["runtime"]={"python":sys.version.split()[0]}
 elif r["kind"]=="encode": o["tokens"]=[b+3 for b in r.get("text", "").encode()]
 else: o["text"]=bytes(t-3 for t in r.get("tokens",[])).decode()
 print(json.dumps(o),flush=True)
`
	if broken {
		code = strings.Replace(code, `[b+3 for b in r.get("text", "").encode()]`, "[-1]", 1)
	}
	for name, raw := range map[string]string{"codec.py": code, "configuration.json": `{"type":"object","additionalProperties":false}`, "pylock.toml": "fixture"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(raw), 0444); err != nil {
			t.Fatal(err)
		}
	}
	ts := trainer
	ts.Source.Repository = "https://example.com/tokenizer.git"
	ts.Directory = dir
	ts.ManifestSHA256 = strings.Repeat("d", 64)
	ts.Manifest = application.Manifest{Kind: "waldo-tokenizer", Schema: 1, Protocol: 1, Name: "test", Entrypoint: application.Entrypoint{Module: "codec"}, Commands: application.Commands{Serve: "serve"}, Schemas: application.Schemas{Configuration: "configuration.json"}, Tokenizer: &application.TokenizerFacts{Name: "app-byte", VocabularySize: 259, SpecialTokens: map[string]int{"pad": 0, "bos": 1, "eos": 2}, Deterministic: true}}
	c.Tokenizer = &TokenizerApplication{Source: ts.Source, Configuration: map[string]any{}}
	if separate {
		c.Tokenizer.Environment = "cpu"
		ts.Manifest.Environments = trainer.Manifest.Environments
	}
	b.External.ResolveSource = func(ctx context.Context, cache string, source application.Source, kind, env string) (application.ResolvedSource, error) {
		if kind == "waldo-tokenizer" {
			return ts, nil
		}
		return resolve(ctx, cache, source, kind, env)
	}
	return b, c, p
}
func TestExternalTokenizerLifecycle(t *testing.T) {
	for _, separate := range []bool{false, true} {
		t.Run(fmt.Sprint(separate), func(t *testing.T) {
			b, c, p := tokenizerLifecycleFixture(t, separate, false)
			trained, err := b.Compose(context.Background(), "app", c, []PreparedStage{p})
			if err != nil {
				t.Fatal(err)
			}
			pin := trained.Plan.Tokenizer
			if pin == nil || pin.Name != "app-byte" || (pin.Environment != nil) != separate {
				t.Fatalf("identity: %+v", pin)
			}
			if len(trained.RunBOMs[0].Execution.External.Launches) != 3 {
				t.Fatal("missing tokenizer launch")
			}
			if _, err = b.Evaluate(context.Background(), "app", p); err != nil {
				t.Fatal(err)
			}
			old, _ := hashJSON(trained.Plan)
			pin.Configuration = map[string]any{"changed": true}
			pin.ConfigurationSHA256, _ = hashJSON(pin.Configuration)
			next, _ := hashJSON(trained.Plan)
			if old == next {
				t.Fatal("configuration absent from identity")
			}
		})
	}
}
func TestExternalTokenizerFailure(t *testing.T) {
	b, c, p := tokenizerLifecycleFixture(t, false, true)
	if _, err := b.Compose(context.Background(), "bad", c, []PreparedStage{p}); err == nil || !strings.Contains(err.Error(), "token ID") {
		t.Fatalf("expected codec error, got %v", err)
	}
}
func TestExternalNativeBPETokenizer(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	artifact, err := tokenizer.TrainByteBPE([]tokenizer.Sample{{ID: "one", Text: "hello hello world"}}, 300, 1024, strings.Repeat("a", 64))
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(artifact)
	var values map[string]any
	if err := decodeJSON(raw, &values, false); err != nil {
		t.Fatal(err)
	}
	c.Architecture.External.Values["vocabulary_size"] = artifact.VocabularySize
	c.Architecture.External.Values["tokenizer"] = map[string]any{"name": artifact.Name, "revision": artifact.Revision, "artifact": values}
	trained, err := b.Compose(context.Background(), "bpe", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	if trained.Plan.Tokenizer != nil {
		t.Fatal("native tokenizer recorded as app")
	}
}

func TestTokenizerStaticValidation(t *testing.T) {
	b, c, _ := tokenizerLifecycleFixture(t, false, false)
	b.External.EnsureEnvironment = func(context.Context, application.ResolvedSource, string, string, string) (pythonenv.Result, error) {
		t.Fatal("static validation executed code")
		return pythonenv.Result{}, nil
	}
	if err := b.CheckExternalCompose(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	c.Tokenizer.Configuration["unknown"] = true
	if err := b.CheckExternalCompose(context.Background(), c); err == nil {
		t.Fatal("invalid configuration accepted")
	}
}

func TestDistributedTrainerKeepsTokenizerSingleProcess(t *testing.T) {
	for _, separate := range []bool{false, true} {
		t.Run(fmt.Sprint(separate), func(t *testing.T) {
			b, c, _ := tokenizerLifecycleFixture(t, separate, false)
			resolve := b.External.ResolveSource
			b.External.ResolveSource = func(ctx context.Context, cache string, source application.Source, kind, environment string) (application.ResolvedSource, error) {
				resolved, err := resolve(ctx, cache, source, kind, environment)
				if kind == "waldo-trainer" {
					resolved.Manifest.LaunchProfiles = []string{"single-process", "distributed"}
				}
				return resolved, err
			}
			b.External.Profile = "distributed"
			b.External.World = applaunch.World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}
			session, err := b.openExternal(context.Background(), c, t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			defer session.close()
			if session.request.Profile != "distributed" || session.request.World.WorldSize != 2 {
				t.Fatal("trainer topology changed")
			}
			if session.tokenizerRequest.Profile != "single-process" || session.tokenizerRequest.World != (applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}) {
				t.Fatal("tokenizer inherited trainer topology")
			}
			if got := session.codec.Count("hello"); got != 5 {
				t.Fatalf("codec count = %d", got)
			}
		})
	}
}
