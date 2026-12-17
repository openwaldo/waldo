// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/evaluation"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/parquet-go/parquet-go"
)

// addEvaluationCorpus adds a second, disjoint corpus to the fixture index and
// returns its corpus BOM as the CLI resolves it.
func addEvaluationCorpus(t *testing.T) corpus.BOM {
	t.Helper()
	cfg, err := config.Load()
	if err != nil {
		t.Fatal(err)
	}
	var data bytes.Buffer
	writer := parquet.NewGenericWriter[shard.Row](&data)
	for _, text := range []string{"Which planet is closest to the sun? Mercury.", "How many legs does a spider have? Eight."} {
		if _, err = writer.Write([]shard.Row{{SHA256: record.TextHash(text), Kind: record.KindPretrain, Text: text, Source: "fixture", License: "CC0-1.0", Tokens: 16}}); err != nil {
			t.Fatal(err)
		}
	}
	if err = writer.Close(); err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(t.TempDir(), "evals.parquet")
	if err = os.WriteFile(source, data.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, filepath.Join(cfg.Index, "index.json"), `{"kind": "index", "schema": 1, "path": "", "entries": [{"name": "books", "type": "dir"}, {"name": "evals", "type": "dir"}]}`)
	writeCLIFile(t, filepath.Join(cfg.Index, "evals", "index.json"), `{"kind": "index", "schema": 1, "path": "evals", "entries": [{"name": "evals.json", "type": "manifest"}]}`)
	writeCLIFile(t, filepath.Join(cfg.Index, "evals", "evals.json"), fmt.Sprintf(`{"kind":"manifest","schema":1,"name":"evals","title":"Evals","description":"Fixture.","license":"CC0-1.0","sources":[{"name":"fixture","source":"Fixture","url":"https://example.test","category":"public-dataset","license_evidence":{"declaration":"CC0-1.0"},"sha256":%q}],"converted_by":{"tool":"test","version":"1","profile":"text","recipe":"test/v1","tokenizer":"byte"},"shards":[{"url":%q,"sha256":%q,"sources":["fixture"],"docs":2,"tokens":32,"bytes":%d}]}`, strings.Repeat("a", 64), source, application.Digest(data.Bytes()), data.Len()))
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"index", "bom", "evals"}, &stdout, &stderr); code != 0 {
		t.Fatalf("index bom: %s", stderr.String())
	}
	var bom corpus.BOM
	if err = json.Unmarshal(stdout.Bytes(), &bom); err != nil {
		t.Fatal(err)
	}
	return bom
}

func writeGateInputs(t *testing.T, source corpus.BOM, accuracy float64) (string, string) {
	t.Helper()
	bom, err := evaluation.NewBOM("fixture", "multiple-choice", "test", source, []evaluation.Metric{{Name: "accuracy", Direction: "max", Threshold: 0.5}}, evaluation.OverlapLimit{FuzzyRatio: 0.8, ShingleWords: 3})
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(bom)
	if err != nil {
		t.Fatal(err)
	}
	directory := t.TempDir()
	bomPath, resultsPath := filepath.Join(directory, "evaluation.json"), filepath.Join(directory, "results.json")
	writeCLIFile(t, bomPath, string(raw))
	digest, err := bom.SHA256()
	if err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, resultsPath, fmt.Sprintf(`{"kind":"openwaldo-evaluation-results","schema":1,"evaluation_bom_sha256":%q,"results":[{"metric":"accuracy","value":%v}]}`, digest, accuracy))
	return bomPath, resultsPath
}

// model gate on an external model checks the corpora its run BOMs pin and
// binds the report to the external model ID, exactly as for native models.
func TestExternalModelGatePassesAndRefuses(t *testing.T) {
	_, inspection := trainedExternalFixture(t, "")
	clean := addEvaluationCorpus(t)
	run := func(bomPath, resultsPath string) (evaluation.GateReport, string, int) {
		t.Helper()
		output := filepath.Join(t.TempDir(), "gate.json")
		var stdout, stderr bytes.Buffer
		code := Run([]string{"model", "gate", "fixture", bomPath, resultsPath, output}, &stdout, &stderr)
		var report evaluation.GateReport
		if raw, err := os.ReadFile(output); err == nil {
			if err = json.Unmarshal(raw, &report); err != nil {
				t.Fatal(err)
			}
		}
		return report, stderr.String(), code
	}

	report, stderr, code := run(writeGateInputs(t, clean, 0.9))
	if code != 0 || !report.Promotion.Passed {
		t.Fatalf("clean external gate: %d %s %+v", code, stderr, report.Promotion)
	}
	if report.ModelID != inspection.Model.ID || len(report.Contamination) != 1 || report.Contamination[0].TrainingBOMSHA256 != inspection.RunBOMs[0].CorpusBOMSHA256 || !report.Contamination[0].Passed || len(report.Contamination[0].Exact) != 0 {
		t.Fatalf("gate report does not bind the external model and its training corpus: %+v", report)
	}

	report, stderr, code = run(writeGateInputs(t, clean, 0.1))
	if code == 0 || report.Promotion.Passed || !strings.Contains(stderr, "did not pass evaluation promotion gates") {
		t.Fatalf("failing metric: %d %s %+v", code, stderr, report.Promotion)
	}

	// Evaluating on the external run's own training corpus is contamination.
	report, stderr, code = run(writeGateInputs(t, inspection.RunBOMs[0].CorpusBOM, 0.9))
	if code == 0 || report.Promotion.Passed || len(report.Contamination) != 1 || report.Contamination[0].Passed || len(report.Contamination[0].Exact) == 0 || !strings.Contains(stderr, "did not pass evaluation promotion gates") {
		t.Fatalf("contaminated external gate: %d %s %+v", code, stderr, report)
	}
}

// An external model started from a base whose history it no longer carries
// cannot show its evaluation is clean, so gate refuses it before scoring.
func TestExternalModelGateRefusesIncompleteHistory(t *testing.T) {
	compose, root := externalCLIFixture(t)
	clean := addEvaluationCorpus(t)
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "parent", compose}, &stdout, &stderr); code != 0 {
		t.Fatalf("train parent: %s", stderr.String())
	}
	raw, err := os.ReadFile(compose)
	if err != nil {
		t.Fatal(err)
	}
	child := filepath.Join(t.TempDir(), "child.yaml")
	writeCLIFile(t, child, strings.Replace(string(raw), "stages:\n", "base: {model: parent}\nstages:\n", 1))
	if code := Run([]string{"model", "train", "child", child}, &stdout, &stderr); code != 0 {
		t.Fatalf("train child: %s", stderr.String())
	}
	bomPath, resultsPath := writeGateInputs(t, clean, 0.9)
	gate := func() (string, int) {
		stdout.Reset()
		stderr.Reset()
		code := Run([]string{"model", "gate", "child", bomPath, resultsPath, filepath.Join(t.TempDir(), "gate.json")}, &stdout, &stderr)
		return stderr.String(), code
	}
	if message, code := gate(); code != 0 {
		t.Fatalf("child with recorded history: %d %s", code, message)
	}
	for _, path := range []string{filepath.Join(root, "parent"), filepath.Join(root, "child", "LINEAGE.json")} {
		if err = os.RemoveAll(path); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(t.TempDir(), "gate.json")
	stdout.Reset()
	stderr.Reset()
	if code := Run([]string{"model", "gate", "child", bomPath, resultsPath, output}, &stdout, &stderr); code == 0 || !strings.Contains(stderr.String(), "training history is not completely recorded") {
		t.Fatalf("child without its base history: %d %s", code, stderr.String())
	}
	if _, err = os.Stat(output); !os.IsNotExist(err) {
		t.Fatal("refused gate wrote a report")
	}
}
