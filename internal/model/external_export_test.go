// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

func TestExternalPublicationRevalidatesAssets(t *testing.T) {
	reference, err := os.ReadFile("testdata/qwen3-published-config.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct{ name, filename, content string }{
		{"_attn_implementation", "config.json", `{"_attn_implementation":null}`},
		{"_attn_implementation-nested", "config.json", `{"text_config":[{"_attn_implementation":null}]}`},
		{"attn_implementation", "config.json", `{"attn_implementation":null}`},
		{"attn_implementation-nested", "config.json", `{"text_config":[{"attn_implementation":null}]}`},
		{"_experts_implementation", "config.json", `{"_experts_implementation":null}`},
		{"_experts_implementation-nested", "config.json", `{"text_config":[{"_experts_implementation":null}]}`},
		{"_experts_implementation_internal", "config.json", `{"_experts_implementation_internal":null}`},
		{"_experts_implementation_internal-nested", "config.json", `{"text_config":[{"_experts_implementation_internal":null}]}`},
		{"experts_implementation", "config.json", `{"experts_implementation":null}`},
		{"experts_implementation-nested", "config.json", `{"text_config":[{"experts_implementation":null}]}`},
		{"quantization_config", "config.json", `{"quantization_config":null}`},
		{"quantization_config-nested", "config.json", `{"text_config":[{"quantization_config":null}]}`},
		{"plain", "config.json", `{"model_type":"qwen3"}`},
		{"reference", "config.json", string(reference)},
		{"auto-map", "config.json", `{"auto_map":{}}`},
		{"attention", "config.json", `{"_attn_implementation_internal":"custom"}`},
		{"nested-hook", "tokenizer_config.json", `{"nested":[{"trust_remote_code":false}]}`},
		{"custom-pipeline", "config.json", `{"custom_pipelines":{"text-generation":{"impl":"custom.Pipeline"}}}`},
		{"auto-class", "tokenizer_config.json", `{"_auto_class":"AutoTokenizer"}`},
		{"pickle", "checkpoint.pkl", "pickle"},
		{"invalid-json", "tokenizer.json", "pickle"},
	} {
		t.Run(test.name, func(t *testing.T) {
			root := t.TempDir()
			i := externalRecordFixture(t, root, "fixture", nil)
			dir := filepath.Join(i.Path, "runs", runDirectoryName(i.Model.Runs[0]))
			a := training.Artifact{Path: "artifacts/" + test.filename, SHA256: sha256Hex([]byte(test.content)), Bytes: int64(len(test.content))}
			if err := os.WriteFile(filepath.Join(dir, a.Path), []byte(test.content), 0644); err != nil {
				t.Fatal(err)
			}
			i.Runs[0].Observation.Artifacts = append(i.Runs[0].Observation.Artifacts, a)
			i.Model.Runs[0].Artifacts = i.Runs[0].Observation.Artifacts
			i.Model.Runs[0].ObservationSHA256, _ = hashJSON(i.Runs[0].Observation)
			for path, value := range map[string]any{filepath.Join(dir, "RUN.json"): i.Runs[0], filepath.Join(i.Path, "MODEL.json"): i.Model, filepath.Join(i.Path, "MODEL-BOM.json"): modelBOM(i.Model)} {
				if err := writeJSONAtomic(path, value); err != nil {
					t.Fatal(err)
				}
			}
			destination := filepath.Join(t.TempDir(), "package")
			_, err := Export(root, "fixture", destination)
			if test.name == "plain" || test.name == "reference" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil {
				t.Fatal("unsafe publication accepted")
			}
			if _, err := os.Stat(destination); !os.IsNotExist(err) {
				t.Fatal("failed export published destination")
			}
		})
	}
}

func TestExternalNativeExportDoesNotLinkOrPublishPrivateFiles(t *testing.T) {
	root := t.TempDir()
	i := externalRecordFixture(t, root, "fixture", nil)
	if err := os.WriteFile(filepath.Join(i.Path, "private.pkl"), []byte("private"), 0600); err != nil {
		t.Fatal(err)
	}
	destination := filepath.Join(t.TempDir(), "package")
	if _, err := Export(root, "fixture", destination); err != nil {
		t.Fatal(err)
	}
	relative := filepath.Join("runs", runDirectoryName(i.Model.Runs[0]), "artifacts/model.safetensors")
	if err := os.WriteFile(filepath.Join(destination, relative), []byte("corrupt"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := VerifyCurrentModelArtifacts(i); err != nil {
		t.Fatalf("export mutation changed managed source: %v", err)
	}
	if _, err := os.Stat(filepath.Join(destination, "private.pkl")); !os.IsNotExist(err) {
		t.Fatal("private file exported")
	}
	if _, err := (Puller{Root: filepath.Join(t.TempDir(), "models")}).PullDirectory("imported", destination, OriginSource{}); err == nil {
		t.Fatal("corrupt native package imported")
	}
}

func TestExternalCheckHistoryValidatesPublishedClosure(t *testing.T) {
	i := externalRecordFixture(t, t.TempDir(), "fixture", nil)
	closure, err := ModelClosure(i)
	if err != nil {
		t.Fatal(err)
	}
	if err := writeJSONAtomic(filepath.Join(i.Path, ClosureFile), closure); err != nil {
		t.Fatal(err)
	}
	if err := CheckHistory(i); err != nil {
		t.Fatal(err)
	}
	closure.Corpora[0].Uses++
	if err := writeJSONAtomic(filepath.Join(i.Path, ClosureFile), closure); err != nil {
		t.Fatal(err)
	}
	if err := CheckHistory(i); err == nil || !strings.Contains(err.Error(), "lineage") {
		t.Fatalf("bad closure accepted: %v", err)
	}
}

func TestExternalNativeExportPreservesParentClosure(t *testing.T) {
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
	closure, err := ModelClosure(imported)
	if err != nil {
		t.Fatal(err)
	}
	if !closure.Complete || len(closure.Corpora) != 1 || closure.Corpora[0].Uses != 2 {
		t.Fatalf("lost inherited training: %+v", closure)
	}
	if imported.Plan.Parent == nil || imported.Plan.Parent.ModelID != parent.Model.ID {
		t.Fatal("lost parent pin")
	}
	if err := CheckHistory(imported); err != nil {
		t.Fatal(err)
	}
}
