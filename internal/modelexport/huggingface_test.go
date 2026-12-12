// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package modelexport

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model"
)

func TestLlamaPackageExportsRejectUnsupportedTokenizersBeforeWriting(t *testing.T) {
	formats := []struct {
		name   string
		export func(context.Context, model.Inspection, string, Options) (string, error)
	}{
		{name: "huggingface", export: ExportHuggingFace},
		{name: "mlx", export: ExportMLX},
	}
	tokenizers := []struct {
		name       string
		tokenizer  model.Tokenizer
		vocabulary uint64
	}{
		{name: "r50k", tokenizer: model.Tokenizer{Name: "tiktoken/r50k_base", Revision: "tiktoken-r50k-base"}, vocabulary: 50259},
		{name: "cl100k", tokenizer: model.Tokenizer{Name: "tiktoken/cl100k_base", Revision: "tiktoken-cl100k-base"}, vocabulary: 100259},
		{name: "wrong byte revision", tokenizer: model.Tokenizer{Name: "byte", Revision: "other"}, vocabulary: 259},
		{name: "wrong byte vocabulary", tokenizer: model.Tokenizer{Name: "byte", Revision: "builtin-byte-schema-1"}, vocabulary: 50259},
		{name: "trained bpe without its artifact", tokenizer: model.Tokenizer{Name: "waldo/byte-bpe", Revision: "unpinned"}, vocabulary: 320},
	}
	for _, format := range formats {
		for _, tokenizer := range tokenizers {
			t.Run(format.name+"/"+tokenizer.name, func(t *testing.T) {
				inspection := model.Inspection{Model: model.ModelRecord{
					Name: "fixture",
					Architecture: model.Architecture{
						Tokenizer: tokenizer.tokenizer, VocabularySize: tokenizer.vocabulary,
					},
				}}
				destination := filepath.Join(t.TempDir(), "export")
				_, err := format.export(context.Background(), inspection, destination, Options{})
				if err == nil || !strings.Contains(err.Error(), format.name+" export currently requires byte@builtin-byte-schema-1 with vocabulary_size 259") {
					t.Fatalf("export error = %v", err)
				}
				if _, err := os.Stat(destination); !os.IsNotExist(err) {
					t.Fatalf("export destination exists or cannot be checked: %v", err)
				}
			})
		}
	}
}

func TestLlamaPackageExportsContinuePastSupportedByteTokenizer(t *testing.T) {
	artifact, _ := writeExportTokenizerFixture(t)
	for name, architecture := range map[string]model.Architecture{
		"byte":        {Tokenizer: model.Tokenizer{Name: "byte", Revision: "builtin-byte-schema-1"}, VocabularySize: 259},
		"trained bpe": {Tokenizer: model.Tokenizer{Name: artifact.Name, Revision: artifact.Revision, Artifact: &artifact}, VocabularySize: uint64(artifact.VocabularySize)},
	} {
		inspection := model.Inspection{Model: model.ModelRecord{Name: "fixture", Architecture: architecture}}
		for _, export := range []func(context.Context, model.Inspection, string, Options) (string, error){ExportHuggingFace, ExportMLX} {
			_, err := export(context.Background(), inspection, filepath.Join(t.TempDir(), "export"), Options{})
			if err == nil || !strings.Contains(err.Error(), "no complete non-simulated run with usable weights") {
				t.Fatalf("supported %s tokenizer did not pass the compatibility check: %v", name, err)
			}
		}
	}
}

// A merge's package carries its round record and outer momentum while its weights are the merge's, and not once a
// run has trained them.
func TestPackageCarriesTheMergesJoinFiles(t *testing.T) {
	source := t.TempDir()
	files := map[string]string{"origin/" + model.RoundFile: "round\n", "origin/artifacts/" + model.MomentumFile: "momentum\n"}
	for path, content := range files {
		if err := os.MkdirAll(filepath.Join(source, filepath.Dir(path)), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(source, path), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	origin := &model.OriginBOM{Artifacts: []model.OriginArtifact{
		{Role: model.RoundRole, Path: "origin/" + model.RoundFile},
		{Role: model.MomentumRole, Path: "origin/artifacts/" + model.MomentumFile},
	}}
	for name, runs := range map[string][]model.RunPin{"merged": nil, "trained": {{State: model.RunComplete}}} {
		directory, roles := t.TempDir(), map[string]string{}
		inspection := model.Inspection{Path: source, Origin: origin, Model: model.ModelRecord{Runs: runs}}
		if err := carryJoinFiles(directory, inspection, roles); err != nil {
			t.Fatal(err)
		}
		round, _ := os.ReadFile(filepath.Join(directory, model.RoundFile))
		momentum, _ := os.ReadFile(filepath.Join(directory, model.MomentumFile))
		carried := string(round) == "round\n" && string(momentum) == "momentum\n" && roles[model.RoundFile] == model.RoundRole && roles[model.MomentumFile] == model.MomentumRole
		if carried != (name == "merged") || (name == "trained" && len(roles) != 0) {
			t.Fatalf("%s: carried %t, roles %v", name, carried, roles)
		}
	}
}
