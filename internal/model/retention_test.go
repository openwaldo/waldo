// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

func TestSelectRetainedCheckpointsKeepsLatestAndBest(t *testing.T) {
	checkpoints := []training.Checkpoint{
		{Step: 1, Tokens: 64},
		{Step: 2, Tokens: 128},
		{Step: 3, Tokens: 192},
		{Step: 4, Tokens: 256},
		{Step: 5, Tokens: 320},
	}
	evaluations := []training.Evaluation{
		{Step: 1, Tokens: 64, Metrics: map[string]float64{"heldout_loss": 2.4}},
		{Step: 2, Tokens: 128, Metrics: map[string]float64{"heldout_loss": 1.1}}, // best
		{Step: 3, Tokens: 192, Metrics: map[string]float64{"heldout_loss": 1.8}},
		{Step: 4, Tokens: 256, Metrics: map[string]float64{"heldout_loss": 1.5}},
		{Step: 5, Tokens: 320, Metrics: map[string]float64{"heldout_loss": 1.6}},
	}

	retained, pruned := selectRetainedCheckpoints(checkpoints, evaluations, 2, "")
	if len(retained) != 3 || retained[0].Step != 2 || retained[1].Step != 4 || retained[2].Step != 5 {
		t.Fatalf("retained steps = %+v, want [2 4 5]", retained)
	}
	if len(pruned) != 2 || pruned[0].Step != 1 || pruned[1].Step != 3 {
		t.Fatalf("pruned steps = %+v, want [1 3]", pruned)
	}

	// artifact_selection == "final" does not need to keep an older best checkpoint.
	retainedFinal, prunedFinal := selectRetainedCheckpoints(checkpoints, evaluations, 2, "final")
	if len(retainedFinal) != 2 || retainedFinal[0].Step != 4 || retainedFinal[1].Step != 5 {
		t.Fatalf("final retained steps = %+v, want [4 5]", retainedFinal)
	}
	if len(prunedFinal) != 3 {
		t.Fatalf("final pruned count = %d, want 3", len(prunedFinal))
	}

	// keepLast == 0 retains everything.
	retainedAll, prunedAll := selectRetainedCheckpoints(checkpoints, evaluations, 0, "")
	if len(retainedAll) != 5 || len(prunedAll) != 0 {
		t.Fatalf("keepLast=0 retained=%d pruned=%d", len(retainedAll), len(prunedAll))
	}
}

func TestStoreStageSelectionOmitsKeepLastCheckpoints(t *testing.T) {
	builder := Builder{Root: t.TempDir()}
	keep := 2
	params, err := training.ResolveParameters(training.Parameters{
		Steps:               4,
		BatchSize:           2,
		SequenceLength:      8,
		LearningRate:        0.001,
		KeepLastCheckpoints: &keep,
	})
	if err != nil {
		t.Fatal(err)
	}
	snapshot := training.StagePreflight{
		Kind:           "openwaldo-stage-preflight",
		Schema:         1,
		IdentitySHA256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
		Parameters:     params,
	}
	if err := builder.storeStageSelection(snapshot); err != nil {
		t.Fatalf("storeStageSelection() error = %v", err)
	}
	data, err := os.ReadFile(builder.stageSelectionPath(snapshot.IdentitySHA256))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("keep_last_checkpoints")) {
		t.Fatalf("shared stage-selection cache should omit keep_last_checkpoints for older-binary compatibility: %s", string(data))
	}
}

func TestTrainPrunesOldCheckpointsWhileKeepingBestAndLatest(t *testing.T) {
	root := t.TempDir()
	backend := backendFunc(func(_ context.Context, request training.Request) (training.Observation, error) {
		losses := []float64{2.5, 1.2, 1.9, 1.6, 1.7}
		for step := int64(1); step <= 5; step++ {
			tokens := step * 64
			dir := filepath.Join(request.ArtifactDirectory, "checkpoints", fmt.Sprintf("step-%08d", step))
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return training.Observation{}, err
			}
			stateData := []byte(fmt.Sprintf(`{"step":%d}`, step))
			statePath := filepath.Join(dir, "state.json")
			if err := os.WriteFile(statePath, stateData, 0o644); err != nil {
				return training.Observation{}, err
			}
			digest := sha256.Sum256(stateData)
			cp := training.Checkpoint{
				Step:   step,
				Tokens: tokens,
				Artifacts: []training.Artifact{{
					Path:   fmt.Sprintf("artifacts/checkpoints/step-%08d/state.json", step),
					SHA256: hex.EncodeToString(digest[:]),
					Bytes:  int64(len(stateData)),
				}},
			}
			request.Report(training.Event{Kind: "checkpoint", Message: "cp", Step: step, Tokens: tokens, Checkpoint: &cp})
			eval := training.Evaluation{Step: step, Tokens: tokens, Metrics: map[string]float64{"heldout_loss": losses[step-1]}}
			request.Report(training.Event{Kind: "evaluation", Message: "eval", Step: step, Tokens: tokens, Evaluation: &eval})
		}

		weightsData := []byte("selected best weights from step 2")
		weightsPath := filepath.Join(request.ArtifactDirectory, "model.safetensors")
		if err := os.WriteFile(weightsPath, weightsData, 0o644); err != nil {
			return training.Observation{}, err
		}
		wd := sha256.Sum256(weightsData)
		finalLoss := 1.7
		return training.Observation{
			Steps:              5,
			ConsumedTokens:     320,
			FinalLoss:          &finalLoss,
			SelectedCheckpoint: &training.CheckpointSelection{Step: 2, Tokens: 128, Metric: "heldout_loss", Value: 1.2},
			Artifacts: []training.Artifact{{
				Path:   "artifacts/model.safetensors",
				SHA256: hex.EncodeToString(wd[:]),
				Bytes:  int64(len(weightsData)),
			}},
		}, nil
	})

	builder := Builder{
		Root:  root,
		NewID: func() (string, error) { return "retain0001", nil },
		Resolver: training.ResolverFunc(func(context.Context, training.ResolveRequest) (training.Selection, error) {
			return testSelection(backend), nil
		}),
	}
	if _, err := builder.Initialize("retain-model", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	keep := 2
	one := int64(1)
	stage := testStage("pretrain")
	stage.Parameters.Steps = 5
	stage.Parameters.CheckpointEvery = &one
	stage.Parameters.EvaluateEvery = &one
	stage.Parameters.KeepLastCheckpoints = &keep

	completed, err := builder.Train(context.Background(), "retain-model", preparedFixture(t, stage))
	if err != nil {
		t.Fatalf("Train failed: %v", err)
	}

	got := completed.Runs[0].Observation.Checkpoints
	if len(got) != 3 || got[0].Step != 2 || got[1].Step != 4 || got[2].Step != 5 {
		t.Fatalf("persisted checkpoints = %+v, want steps [2 4 5]", got)
	}

	runDir := filepath.Join(root, "retain-model", "runs", runDirectoryName(completed.Model.Runs[0]))
	for _, prunedStep := range []int64{1, 3} {
		prunedDir := filepath.Join(runDir, "artifacts", "checkpoints", fmt.Sprintf("step-%08d", prunedStep))
		if _, err := os.Stat(prunedDir); !os.IsNotExist(err) {
			t.Fatalf("expected pruned checkpoint dir %s to be removed, stat err=%v", prunedDir, err)
		}
	}
	for _, keptStep := range []int64{2, 4, 5} {
		keptFile := filepath.Join(runDir, "artifacts", "checkpoints", fmt.Sprintf("step-%08d", keptStep), "state.json")
		if _, err := os.Stat(keptFile); err != nil {
			t.Fatalf("expected kept checkpoint file %s to exist: %v", keptFile, err)
		}
	}
}
