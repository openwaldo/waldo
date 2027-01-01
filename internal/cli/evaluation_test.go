// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/evaluation"
	"github.com/openwaldo/waldo/internal/index"
)

func TestGateResultReportsFailureInBothOutputModes(t *testing.T) {
	for _, passed := range []bool{false, true} {
		for _, structured := range []bool{false, true} {
			gate := evaluation.GateReport{Promotion: evaluation.Promotion{Passed: passed}}
			var stdout bytes.Buffer
			err := writeGateResult(Context{JSON: structured}, &stdout, "test", "gate.json", gate)
			if (err == nil) != passed {
				t.Errorf("json=%t passed=%t: got error %v", structured, passed, err)
			}
			if structured {
				var response struct {
					Output string                `json:"output"`
					Gate   evaluation.GateReport `json:"gate"`
				}
				if err := json.Unmarshal(stdout.Bytes(), &response); err != nil || response.Output != "gate.json" || response.Gate.Promotion.Passed != passed {
					t.Errorf("unexpected gate output %q: %v", stdout.String(), err)
				}
			}
		}
	}
}

func TestEvaluationBOMReportsGateDigest(t *testing.T) {
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	books := filepath.Join(fixtureCLIIndex(t), "books")
	path := filepath.Join(books, "books.json")
	manifest, err := index.LoadManifest(path)
	if err != nil {
		t.Fatal(err)
	}
	manifest.Sources[0].Category = index.SourcePublicDataset
	manifest.Sources[0].LicenseEvidence = &index.LicenseEvidence{Declaration: "CC0-1.0"}
	data, err := json.Marshal(manifest)
	if err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, path, string(data))
	definition := filepath.Join(t.TempDir(), "eval.yaml")
	writeCLIFile(t, definition, fmt.Sprintf(`kind: waldo-evaluation-definition
schema: 1
name: core
task: multiple-choice
split: test
corpora: [%q]
metrics: [{name: accuracy, direction: max, threshold: 0.5}]
contamination: {fuzzy_ratio: 0.8, shingle_words: 13}`, books))
	for _, structured := range []bool{false, true} {
		output := filepath.Join(t.TempDir(), "evaluation.json")
		args := []string{"model", "evaluation-bom", definition, output}
		if structured {
			args = append([]string{"--json"}, args...)
		}
		var stdout, stderr bytes.Buffer
		if code := Run(args, &stdout, &stderr); code != 0 {
			t.Fatalf("exit %d: %s", code, &stderr)
		}
		var bom evaluation.BOM
		if err := readStrictJSON(output, &bom); err != nil {
			t.Fatal(err)
		}
		want, err := bom.SHA256()
		if err != nil {
			t.Fatal(err)
		}
		if structured {
			var response struct {
				EvaluationBOMSHA256 string `json:"evaluation_bom_sha256"`
			}
			if err := json.Unmarshal(stdout.Bytes(), &response); err != nil || response.EvaluationBOMSHA256 != want {
				t.Errorf("evaluation_bom_sha256 = %q, %v, want %q", response.EvaluationBOMSHA256, err, want)
			}
		} else if !strings.Contains(stdout.String(), want) {
			t.Errorf("output %q missing gate digest %s (definition %s)", stdout.String(), want, bom.DefinitionSHA256)
		}
	}
}
