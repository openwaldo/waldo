// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	git "github.com/go-git/go-git/v5"
	"github.com/go-git/go-git/v5/plumbing/object"
	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/openwaldo/waldo/internal/testpython"
	"github.com/parquet-go/parquet-go"
)

// Seed a genuine pinned source cache, then use the production resolver and
// environment installer. The fixture needs no network or third-party wheels.
func externalCLIFixture(t *testing.T, output ...string) (string, string) {
	t.Helper()
	python := testpython.Require(t)
	t.Setenv("WALDO_APPLICATION_PYTHON", python.Path)
	root := t.TempDir()
	models := filepath.Join(root, "models")
	index := fixtureCLIIndex(t)
	t.Cleanup(func() {
		filepath.Walk(root, func(path string, info os.FileInfo, err error) error {
			if err == nil && info.IsDir() {
				return os.Chmod(path, 0755)
			}
			return err
		})
	})
	code, err := os.ReadFile("../model/testdata/external.py")
	if err != nil {
		t.Fatal(err)
	}
	distributed := len(output) > 0 && output[0] == "distributed"
	// Compatibility fixtures may supply a different deterministic weights writer.
	if len(output) > 2 {
		start := strings.Index(string(code), "def weights(value):")
		end := strings.Index(string(code), "def save(")
		code = []byte(string(code[:start]) + output[2] + "\n\n" + string(code[end:]))
	}
	manifest := fmt.Sprintf(`kind: waldo-trainer
schema: 1
name: fixture
protocol: 1
entrypoint: {module: app}
commands: {resolve: resolve, train: train, evaluate: evaluate}
launch_profiles: [single-process]
objectives: [causal-language-modeling]
output: safetensors
schemas: {architecture: architecture.json, parameters: parameters.json}
environments:
  cpu: {kind: python-lock, lock: pylock.toml, python: %q}
`, python.Version)
	if distributed {
		manifest = strings.Replace(manifest, "launch_profiles: [single-process]", "launch_profiles: [single-process, distributed]", 1)
	}
	if len(output) > 0 && output[0] == "huggingface" {
		manifest = strings.Replace(manifest, "output: safetensors", "output: huggingface", 1)
		// An optional second argument replaces the published Python artifact list.
		published := "artifact, save(begin['paths']['artifacts'], 'config.json', b'{\"model_type\":\"qwen3\"}', 'configuration', 'json'), save(begin['paths']['artifacts'], 'tokenizer.json', b'{}', 'tokenizer', 'json'), save(begin['paths']['artifacts'], 'tokenizer_config.json', b'{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}', 'tokenizer', 'json')"
		if len(output) > 1 {
			published = output[1]
		}
		code = []byte(strings.ReplaceAll(string(code), "artifacts=[artifact], artifact_profile='safetensors'", "artifacts=["+published+"], artifact_profile='huggingface'"))
	}
	// A safetensors trainer may also publish JSON configuration and tokenizer
	// files; the optional second argument lists them.
	if len(output) > 1 && output[0] == "safetensors" {
		code = []byte(strings.ReplaceAll(string(code), "artifacts=[artifact], artifact_profile='safetensors'", "artifacts=["+output[1]+"], artifact_profile='safetensors'"))
	}
	if distributed {
		// WALDO streams each node only its ranks' sequences; each rank reports
		// global consumption, as an all-reduce would. A trainer that records
		// what it was handed in its scratch directory lets tests see a
		// secondary's view of the stage.
		for old, new := range map[string]string{
			"micro_batch_sequences=request['data']['batch_size'], accumulation_steps=1, world_size=1": "micro_batch_sequences=request['data']['batch_size']//request['world']['world_size'], accumulation_steps=1, world_size=request['world']['world_size']",
			"batch = begin['data']['batch_size']\n":                                                   "batch = begin['data']['batch_size'] // begin['world']['nodes']\n",
			"state['tokens'] += n\n":                                                                  "state['tokens'] += n * begin['world']['nodes']\n",
			"state['counts'][corpus] = state['counts'].get(corpus, 0) + n\n":                          "state['counts'][corpus] = state['counts'].get(corpus, 0) + n * begin['world']['nodes']\n",
			"def evaluation(step, tokens):":                                                           "if command == 'train':\n    with open(os.path.join(begin['paths']['scratch'], 'observed.json'), 'w') as f:\n        json.dump(dict(world=begin['world'], resume=begin['resume']['step'] if begin['resume'] else 0, records=len(records)), f)\n\ndef evaluation(step, tokens):",
		} {
			if strings.Count(string(code), old) != 1 {
				t.Fatalf("fixture trainer layout changed near %q", old)
			}
			code = []byte(strings.Replace(string(code), old, new, 1))
		}
	}
	files := map[string][]byte{"app.py": code, "waldo-trainer.yaml": []byte(manifest), "architecture.json": []byte(`{"type":"object"}`), "parameters.json": []byte(`{"type":"object","properties":{"rate":{"type":"number"}},"additionalProperties":false}`), "pylock.toml": []byte("lock-version = \"1.0\"\ncreated-by = \"waldo-test\"\npackages = []\n")}
	if distributed {
		// torchrun stand-in: the launch contract is checked in Go; this runs
		// the trainer module in one process without PyTorch.
		files["torch/__init__.py"] = nil
		files["torch/distributed/__init__.py"] = nil
		files["torch/distributed/run.py"] = []byte("import runpy,sys\ni=sys.argv.index('-m')\nmodule=sys.argv[i+1]\nsys.argv=[module]+sys.argv[i+2:]\nrunpy.run_module(module,run_name='__main__')\n")
	}
	repoPath := filepath.Join(root, "repo")
	repo, err := git.PlainInit(repoPath, false)
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range files {
		if err = os.MkdirAll(filepath.Dir(filepath.Join(repoPath, name)), 0755); err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(repoPath, name), data, 0644); err != nil {
			t.Fatal(err)
		}
	}
	work, err := repo.Worktree()
	if err != nil {
		t.Fatal(err)
	}
	if err = work.AddWithOptions(&git.AddOptions{All: true}); err != nil {
		t.Fatal(err)
	}
	commit, err := work.Commit("fixture", &git.CommitOptions{Author: &object.Signature{Name: "WALDO Test", Email: "test@example.invalid", When: time.Unix(1, 0)}})
	if err != nil {
		t.Fatal(err)
	}
	repository := "https://example.invalid/trainer.git"
	key, _ := json.Marshal([]string{repository, commit.String()})
	entry := filepath.Join(models, ".applications", "sources", application.Digest(key))
	if _, err = git.PlainClone(filepath.Join(entry, "git"), true, &git.CloneOptions{URL: repoPath, NoCheckout: true}); err != nil {
		t.Fatal(err)
	}
	checkout := filepath.Join(entry, "checkout")
	if err = os.MkdirAll(checkout, 0755); err != nil {
		t.Fatal(err)
	}
	for name, data := range files {
		if err = os.MkdirAll(filepath.Dir(filepath.Join(checkout, name)), 0755); err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(filepath.Join(checkout, name), data, 0444); err != nil {
			t.Fatal(err)
		}
	}
	if err = filepath.Walk(checkout, func(path string, info os.FileInfo, err error) error {
		if err == nil && info.IsDir() {
			return os.Chmod(path, 0555)
		}
		return err
	}); err != nil {
		t.Fatal(err)
	}
	var data bytes.Buffer
	writer := parquet.NewGenericWriter[shard.Row](&data)
	for _, text := range []string{strings.Repeat("first record ", 30), strings.Repeat("second record ", 30)} {
		if _, err = writer.Write([]shard.Row{{SHA256: record.TextHash(text), Kind: record.KindPretrain, Text: text, Source: "fixture", License: "CC0-1.0", Tokens: 128}}); err != nil {
			t.Fatal(err)
		}
	}
	if err = writer.Close(); err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(root, "data.parquet")
	if err = os.WriteFile(source, data.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, filepath.Join(index, "books", "books.json"), fmt.Sprintf(`{"kind":"manifest","schema":1,"name":"books","title":"Books","description":"Fixture.","license":"CC0-1.0","sources":[{"name":"fixture","source":"Fixture","url":"https://example.test","category":"public-dataset","license_evidence":{"declaration":"CC0-1.0"},"sha256":%q}],"converted_by":{"tool":"test","version":"1","profile":"text","recipe":"test/v1","tokenizer":"byte"},"shards":[{"url":%q,"sha256":%q,"sources":["fixture"],"docs":2,"tokens":256,"bytes":%d}]}`, strings.Repeat("a", 64), source, application.Digest(data.Bytes()), data.Len()))
	t.Setenv("WALDO_CONFIG", filepath.Join(root, "config.json"))
	if err = config.Save(config.Config{Index: index, Model: config.Model{Root: models, Backend: "fake"}, Lookaside: config.Lookaside{Scratch: filepath.Join(root, "scratch"), Cache: filepath.Join(root, "cache"), RetainCompleted: true}}); err != nil {
		t.Fatal(err)
	}
	compose := filepath.Join(root, "compose.yaml")
	writeCLIFile(t, compose, fmt.Sprintf(`kind: waldo-model-compose
schema: 1
trainer:
  source: {repository: %s, commit: %s, path: .}
  environment: cpu
architecture:
  model_type: fixture
  vocabulary_size: 259
  tokenizer: {name: byte, revision: builtin-byte-schema-1}
stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora: [books]
    parameters:
      tokens: 128
      batch_size: 2
      sequence_length: 32
      seed: 7
      evaluation_seed: 17
      evaluate_every: 1
      checkpoint_every: 1
      artifact_selection: final
      external_trainer_parameters: {}
`, repository, commit.String()))
	return compose, models
}
func TestExternalCLITrainContinueEvaluate(t *testing.T) {
	compose, models := externalCLIFixture(t)
	command, args, err := parseCobraCommand(t, []string{"model", "train"}, []string{"fixture", compose})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	command.Execution = ctx
	command.Progress = func(p model.Progress) {
		if p.Training != nil && p.Training.Kind == "checkpoint" {
			cancel()
		}
	}
	var stdout, stderr bytes.Buffer
	if err = runModelTrain(command, args, &stdout, &stderr); err == nil {
		t.Fatal("expected interruption")
	}
	interrupted, err := model.Inspect(models, "fixture")
	if err != nil {
		t.Fatalf("%v; %s", err, stderr.String())
	}
	for _, args := range [][]string{{"model", "continue", "fixture"}, {"model", "train", "fixture", compose, "--evaluate-only"}} {
		stdout.Reset()
		stderr.Reset()
		if code := Run(args, &stdout, &stderr); code != 0 {
			t.Fatalf("%v: %d %s", args, code, stderr.String())
		}
	}
	completed, err := model.Inspect(models, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if len(completed.Runs) != 1 || len(completed.Runs[0].Attempts) != 2 || completed.Runs[0].ID != interrupted.Runs[0].ID || completed.Runs[0].State != model.RunComplete {
		t.Fatalf("bad lifecycle: %+v", completed.Runs)
	}
	if !strings.Contains(stdout.String(), "held-out loss") {
		t.Fatal(stdout.String())
	}
}
