// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A model starting from its base's weights appears only once they're in it: a copy that fails, as a crash would leave
// it, leaves no model nothing can inspect and no name a retry finds taken.
func TestAModelFromABaseAppearsOnlyWithItsWeights(t *testing.T) {
	root := t.TempDir()
	base := Inspection{
		Path:   filepath.Join(t.TempDir(), "base"), // its weights are missing
		Model:  ModelRecord{OriginBOMSHA256: "origin", OriginArtifacts: []OriginArtifact{{Path: "origin/artifacts/model.safetensors"}}},
		Origin: &OriginBOM{Artifacts: []OriginArtifact{{Path: "origin/artifacts/model.safetensors"}}},
	}
	compose := Compose{Kind: "waldo-model-compose", Schema: 1, Architecture: testArchitecture(), Base: &ComposeBase{Model: "base"}}

	if _, err := (Builder{Root: root}).initializeFromOrigin("child", compose, base); err == nil {
		t.Fatal("a model was made without its base's weights")
	}

	if _, err := os.Stat(filepath.Join(root, "child")); !os.IsNotExist(err) {
		t.Fatalf("the failed copy left a model directory: %v", err)
	}
}

// A model directory a killed compose left half made, with a copy of its base's weights, is swept by a later one once
// it's a day old; one younger may be another compose's, under way.
func TestAComposeSweepsAKilledOnesLeftovers(t *testing.T) {
	root := t.TempDir()
	old, young := filepath.Join(root, ".waldo-model-old"), filepath.Join(root, ".waldo-model-young")
	for _, directory := range []string{old, young} {
		if err := os.MkdirAll(filepath.Join(directory, "weights"), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	day := time.Now().Add(-25 * time.Hour)
	if err := os.Chtimes(old, day, day); err != nil {
		t.Fatal(err)
	}
	if _, err := (Builder{Root: root}).Initialize("smoke", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(old); !os.IsNotExist(err) {
		t.Errorf("a day-old leftover stays: %v", err)
	}
	if _, err := os.Stat(young); err != nil {
		t.Errorf("a compose under way lost its directory: %v", err)
	}
}
