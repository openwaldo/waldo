// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

// publishExternalFile records one more published artifact on the fixture's
// only run, with a matching file, hash and size, so only the publication
// allowlist itself can refuse it.
func publishExternalFile(t *testing.T, i Inspection, path, content string) {
	t.Helper()
	dir := filepath.Join(i.Path, "runs", runDirectoryName(i.Model.Runs[0]))
	if err := os.MkdirAll(filepath.Dir(filepath.Join(dir, path)), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, path), []byte(content), 0644); err != nil {
		t.Fatal(err)
	}
	a := training.Artifact{Path: path, SHA256: sha256Hex([]byte(content)), Bytes: int64(len(content))}
	i.Runs[0].Observation.Artifacts = append(i.Runs[0].Observation.Artifacts, a)
	i.Model.Runs[0].Artifacts = i.Runs[0].Observation.Artifacts
	i.Model.Runs[0].ObservationSHA256, _ = hashJSON(i.Runs[0].Observation)
	for path, value := range map[string]any{filepath.Join(dir, "RUN.json"): i.Runs[0], filepath.Join(i.Path, "MODEL.json"): i.Model, filepath.Join(i.Path, "MODEL-BOM.json"): modelBOM(i.Model)} {
		if err := writeJSONAtomic(path, value); err != nil {
			t.Fatal(err)
		}
	}
}

func TestExternalPublicationRefusesUnmanagedPaths(t *testing.T) {
	for _, test := range []struct{ name, path, content, want string }{
		{"outside-artifacts", "config.json", `{}`, "invalid external published path"},
		{"nested", "artifacts/sub/config.json", `{}`, "invalid external published path"},
		// A pickle need not fail JSON parsing to be refused: the name decides.
		{"pickle-name", "artifacts/checkpoint.pkl", `{}`, "requires Safetensors weights or JSON assets"},
		{"binary-weights", "artifacts/pytorch_model.bin", `{}`, "requires Safetensors weights or JSON assets"},
	} {
		t.Run(test.name, func(t *testing.T) {
			root := t.TempDir()
			i := externalRecordFixture(t, root, "fixture", nil)
			publishExternalFile(t, i, test.path, test.content)
			current, err := Inspect(root, "fixture")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := ExternalPublishedArtifacts(current, 0); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("want %q, got %v", test.want, err)
			}
			destination := filepath.Join(t.TempDir(), "package")
			if _, err := Export(root, "fixture", destination); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("export: want %q, got %v", test.want, err)
			}
			if _, err := os.Stat(destination); !os.IsNotExist(err) {
				t.Fatal("refused export left a destination")
			}
		})
	}
}

func TestCopyExternalPublicationRequiresExternalModel(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "fixture", nil)
	i.Model.Kind = "waldo-model"
	destination := filepath.Join(t.TempDir(), "copy")
	if _, err := CopyExternalPublication(i, destination); err == nil || err.Error() != "external model required" {
		t.Fatalf("native model copied as external publication: %v", err)
	}
	if _, err := os.Stat(destination); !os.IsNotExist(err) {
		t.Fatal("refused publication wrote files")
	}
}

func TestExternalExportRefusesDisagreeingClosure(t *testing.T) {
	root := t.TempDir()
	i := externalRecordFixture(t, root, "fixture", nil)
	closure, err := ModelClosure(i)
	if err != nil {
		t.Fatal(err)
	}
	closure.Corpora[0].Uses++
	if err := writeJSONAtomic(filepath.Join(i.Path, ClosureFile), closure); err != nil {
		t.Fatal(err)
	}
	destination := filepath.Join(t.TempDir(), "package")
	if _, err := Export(root, "fixture", destination); err == nil || !strings.Contains(err.Error(), "disagrees with external lineage") {
		t.Fatalf("export published a disagreeing closure: %v", err)
	}
}

// The waldo package carries the provenance and closure documents itself, and
// import keeps them, so the history is inspectable without the source store.
func TestExternalNativeExportCarriesProvenanceAndClosure(t *testing.T) {
	root := t.TempDir()
	parent := externalRecordFixture(t, root, "parent", nil)
	child := externalRecordFixture(t, root, "child", &parent)
	destination := filepath.Join(t.TempDir(), "export")
	if _, err := Export(root, child.Model.Name, destination); err != nil {
		t.Fatal(err)
	}
	imported, err := (Puller{Root: filepath.Join(t.TempDir(), "models")}).PullDirectory("alias", destination, OriginSource{})
	if err != nil {
		t.Fatal(err)
	}
	expected, err := ModelClosure(child)
	if err != nil {
		t.Fatal(err)
	}
	runBOM, err := os.ReadFile(filepath.Join(child.Path, "runs", runDirectoryName(child.Model.Runs[0]), "RUN-BOM.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, directory := range []string{destination, imported.Path} {
		provenance, err := os.ReadFile(filepath.Join(directory, "provenance-"+child.Model.Runs[0].BOMSHA256+".json"))
		if err != nil || !bytes.Equal(provenance, runBOM) {
			t.Fatalf("%s: provenance is not the run BOM: %v", directory, err)
		}
		data, err := os.ReadFile(filepath.Join(directory, ClosureFile))
		if err != nil {
			t.Fatal(err)
		}
		var recorded TrainingClosure
		if err := json.Unmarshal(data, &recorded); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(recorded, expected) {
			t.Fatalf("%s: closure %+v, want %+v", directory, recorded, expected)
		}
	}
}
