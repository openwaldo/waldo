// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"crypto/sha256"
	"encoding/hex"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

func TestArchitectureValidatesSeedCrystalInitializations(t *testing.T) {
	base := Architecture{
		Family:           "decoder-transformer",
		ContextTokens:    256,
		VocabularySize:   259,
		HiddenSize:       64,
		IntermediateSize: 128,
		Layers:           4,
		AttentionHeads:   4,
		KeyValueHeads:    2,
		TieEmbeddings:    true,
		ParameterDType:   "float32",
		Tokenizer: Tokenizer{
			Name:     "byte",
			Revision: training.ByteTokenizerRevision,
		},
	}

	for _, mode := range []string{"", "normal", "depth-scaled", "stiefel-depth-scaled", "axial-crystal"} {
		arch := base
		arch.Initialization = mode
		if err := arch.Validate(); err != nil {
			t.Fatalf("initialization %q failed validation: %v", mode, err)
		}
	}

	invalid := base
	invalid.Initialization = "xavier-unsupported"
	if err := invalid.Validate(); err == nil || !strings.Contains(err.Error(), "unsupported architecture initialization") {
		t.Fatalf("invalid initialization error = %v", err)
	}
}

func TestValidateBackendObservationSpectralRankBounds(t *testing.T) {
	dir := t.TempDir()
	artifactsDir := filepath.Join(dir, "artifacts")
	if err := os.MkdirAll(artifactsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	payload := []byte("weights")
	weightsPath := filepath.Join(artifactsDir, "model.safetensors")
	if err := os.WriteFile(weightsPath, payload, 0o644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(payload)
	planned := PlannedStage{
		PlannedTokens: 64,
		Parameters:    training.Parameters{Steps: 4},
	}
	baseObs := func(step0, final *float64) training.Observation {
		return training.Observation{
			Steps:                   4,
			ConsumedTokens:          64,
			Step0OProjEffectiveRank: step0,
			FinalOProjEffectiveRank: final,
			Artifacts: []training.Artifact{{
				Path:   "artifacts/model.safetensors",
				SHA256: hex.EncodeToString(sum[:]),
				Bytes:  int64(len(payload)),
			}},
		}
	}
	ptr := func(v float64) *float64 { return &v }

	if err := validateBackendObservation(dir, planned, baseObs(ptr(1.0), ptr(0.445))); err != nil {
		t.Fatalf("valid spectral rank observation failed: %v", err)
	}

	for _, bad := range []float64{0.0, -0.5, 1.05, math.NaN(), math.Inf(1)} {
		if err := validateBackendObservation(dir, planned, baseObs(ptr(bad), ptr(0.5))); err == nil {
			t.Fatalf("accepted invalid step0_o_proj_effective_rank %v", bad)
		}
		if err := validateBackendObservation(dir, planned, baseObs(ptr(1.0), ptr(bad))); err == nil {
			t.Fatalf("accepted invalid final_o_proj_effective_rank %v", bad)
		}
	}
}
