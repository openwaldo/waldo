// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

func retentionStage(name string, steps int64, keep *int64) Stage {
	stage := testStage(name)
	stage.Parameters.Steps = steps
	checkpointEvery := int64(1)
	stage.Parameters.CheckpointEvery = &checkpointEvery
	stage.Parameters.KeepLastCheckpoints = keep
	return stage
}

func retentionBuilder(root string, backend training.Backend) Builder {
	return Builder{
		Root: root,
		NewID: func() (string, error) {
			return "retention0001", nil
		},
		Resolver: training.ResolverFunc(func(context.Context, training.ResolveRequest) (training.Selection, error) {
			return testSelection(backend), nil
		}),
	}
}

func writeRetentionArtifact(t *testing.T, artifactDirectory, logical string, data []byte) training.Artifact {
	t.Helper()
	path := filepath.Join(artifactDirectory, filepath.FromSlash(strings.TrimPrefix(logical, "artifacts/")))
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	digest := sha256.Sum256(data)
	return training.Artifact{Path: logical, SHA256: hex.EncodeToString(digest[:]), Bytes: int64(len(data))}
}

func emitRetentionCheckpoint(t *testing.T, request training.Request, step, tokens int64) training.Checkpoint {
	t.Helper()
	logical := fmt.Sprintf("artifacts/checkpoints/step-%08d/state.json", step)
	data := []byte(fmt.Sprintf("{\"kind\":\"waldo-test-checkpoint\",\"schema\":1,\"step\":%d}\n", step))
	artifact := writeRetentionArtifact(t, request.ArtifactDirectory, logical, data)
	checkpoint := training.Checkpoint{Step: step, Tokens: tokens, Artifacts: []training.Artifact{artifact}}
	request.Report(training.Event{Kind: "checkpoint", Message: fmt.Sprintf("checkpoint step %d persisted", step), Step: step, Tokens: tokens, Checkpoint: &checkpoint})
	return checkpoint
}

func pruneRetentionCheckpoint(t *testing.T, request training.Request, step int64, report bool) {
	t.Helper()
	path := filepath.Join(request.ArtifactDirectory, "checkpoints", fmt.Sprintf("step-%08d", step))
	if err := os.RemoveAll(path); err != nil {
		t.Fatal(err)
	}
	if report {
		request.Report(training.Event{Kind: "checkpoint_pruned", Message: fmt.Sprintf("checkpoint step %d pruned", step), Step: step, FreedBytes: 42})
	}
}

func finalRetentionObservation(t *testing.T, request training.Request, steps, tokens int64, checkpoints []training.Checkpoint) training.Observation {
	t.Helper()
	artifact := writeRetentionArtifact(t, request.ArtifactDirectory, "artifacts/model.safetensors", []byte("retained model weights"))
	loss := 0.5
	return training.Observation{
		Steps: steps, ConsumedTokens: tokens, FinalLoss: &loss,
		Checkpoints: checkpoints,
		Evaluations: []training.Evaluation{{Step: steps, Tokens: tokens, Metrics: map[string]float64{"heldout_loss": 0.75}}},
		Artifacts:   []training.Artifact{artifact},
	}
}

func checkpointSteps(checkpoints []training.Checkpoint) []int64 {
	steps := make([]int64, len(checkpoints))
	for index, checkpoint := range checkpoints {
		steps[index] = checkpoint.Step
	}
	return steps
}

func TestMergeProgressUsesRetainedCheckpoints(t *testing.T) {
	progress := &training.Progress{Checkpoints: []training.Checkpoint{{Step: 1}, {Step: 2}, {Step: 3}}}
	observation := training.Observation{Checkpoints: []training.Checkpoint{{Step: 2}, {Step: 3}, {Step: 4}}}
	merged := mergeProgress(progress, observation)
	if got := checkpointSteps(merged.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3, 4}) {
		t.Fatalf("merged retained checkpoints = %v", got)
	}
}

func TestTrainCompletesAfterCheckpointPrune(t *testing.T) {
	root := t.TempDir()
	keep := int64(2)
	backend := backendFunc(func(_ context.Context, request training.Request) (training.Observation, error) {
		if request.Resume != nil {
			return training.Observation{}, fmt.Errorf("unexpected resume: %+v", request.Resume)
		}
		checkpoints := make([]training.Checkpoint, 0, 2)
		for step := int64(1); step <= 4; step++ {
			checkpoints = append(checkpoints, emitRetentionCheckpoint(t, request, step, step*64))
			if step == 3 {
				pruneRetentionCheckpoint(t, request, 1, true)
				checkpoints = checkpoints[1:]
			}
			if step == 4 {
				pruneRetentionCheckpoint(t, request, 2, true)
				checkpoints = checkpoints[1:]
			}
		}
		return finalRetentionObservation(t, request, 4, 256, checkpoints), nil
	})
	builder := retentionBuilder(root, backend)
	if _, err := builder.Initialize("prune-complete", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	completed, err := builder.Train(context.Background(), "prune-complete", preparedFixture(t, retentionStage("pretrain", 4, &keep)))
	if err != nil {
		t.Fatalf("Train with pruned checkpoints failed: %v", err)
	}
	if completed.Runs[0].State != RunComplete {
		t.Fatalf("run = %+v", completed.Runs[0])
	}
	if got := checkpointSteps(completed.Runs[0].Observation.Checkpoints); !reflect.DeepEqual(got, []int64{3, 4}) {
		t.Fatalf("completed retained checkpoints = %v", got)
	}
}

func TestResumeAfterCheckpointPruneWorks(t *testing.T) {
	root := t.TempDir()
	keep := int64(2)
	attempts := 0
	backend := backendFunc(func(_ context.Context, request training.Request) (training.Observation, error) {
		attempts++
		switch attempts {
		case 1:
			if request.Resume != nil {
				return training.Observation{}, fmt.Errorf("unexpected resume on first attempt: %+v", request.Resume)
			}
			emitRetentionCheckpoint(t, request, 1, 64)
			emitRetentionCheckpoint(t, request, 2, 128)
			emitRetentionCheckpoint(t, request, 3, 192)
			pruneRetentionCheckpoint(t, request, 1, true)
			return training.Observation{}, context.Canceled
		case 2:
			if request.Resume == nil || request.Resume.Step != 3 {
				return training.Observation{}, fmt.Errorf("resume point = %+v", request.Resume)
			}
			if got := checkpointSteps(request.Resume.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3}) {
				return training.Observation{}, fmt.Errorf("resume checkpoints = %v", got)
			}
			if len(request.Resume.Paths) != len(request.Resume.Checkpoint.Artifacts) {
				return training.Observation{}, fmt.Errorf("resume paths = %v", request.Resume.Paths)
			}
			for _, path := range request.Resume.Paths {
				if _, err := os.Stat(path); err != nil {
					return training.Observation{}, fmt.Errorf("resume path %s: %w", path, err)
				}
			}
			checkpoint := emitRetentionCheckpoint(t, request, 4, 256)
			pruneRetentionCheckpoint(t, request, 2, true)
			return finalRetentionObservation(t, request, 4, 256, []training.Checkpoint{request.Resume.Checkpoints[1], checkpoint}), nil
		default:
			return training.Observation{}, fmt.Errorf("unexpected attempt %d", attempts)
		}
	})
	builder := retentionBuilder(root, backend)
	if _, err := builder.Initialize("prune-resume", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	prepared := preparedFixture(t, retentionStage("pretrain", 4, &keep))
	if _, err := builder.Train(context.Background(), "prune-resume", prepared); !errors.Is(err, context.Canceled) {
		t.Fatalf("first Train error = %v", err)
	}
	interrupted, err := Inspect(root, "prune-resume")
	if err != nil {
		t.Fatal(err)
	}
	if len(interrupted.Model.Runs) != 1 || interrupted.Runs[0].State != RunInterrupted || interrupted.Model.Runs[0].Resume == nil {
		t.Fatalf("interrupted run = %+v / %+v", interrupted.Model.Runs, interrupted.Runs)
	}
	if got := checkpointSteps(interrupted.Runs[0].Progress.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3}) {
		t.Fatalf("durable progress checkpoints = %v", got)
	}
	if got := checkpointSteps(interrupted.Model.Runs[0].Resume.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3}) {
		t.Fatalf("durable resume checkpoints = %v", got)
	}
	completed, err := builder.Train(context.Background(), "prune-resume", prepared)
	if err != nil {
		t.Fatalf("resume after prune failed: %v", err)
	}
	if attempts != 2 || completed.Runs[0].State != RunComplete {
		t.Fatalf("attempts = %d, run = %+v", attempts, completed.Runs[0])
	}
	if got := checkpointSteps(completed.Runs[0].Observation.Checkpoints); !reflect.DeepEqual(got, []int64{3, 4}) {
		t.Fatalf("completed retained checkpoints = %v", got)
	}
}

func TestResumeSkipsCheckpointPrunedWithoutEvent(t *testing.T) {
	root := t.TempDir()
	keep := int64(2)
	attempts := 0
	backend := backendFunc(func(_ context.Context, request training.Request) (training.Observation, error) {
		attempts++
		switch attempts {
		case 1:
			if request.Resume != nil {
				return training.Observation{}, fmt.Errorf("unexpected resume on first attempt: %+v", request.Resume)
			}
			emitRetentionCheckpoint(t, request, 1, 64)
			emitRetentionCheckpoint(t, request, 2, 128)
			emitRetentionCheckpoint(t, request, 3, 192)
			// Remove the artifacts without a prune event, as if WALDO died
			// between the worker prune and durable event persistence.
			pruneRetentionCheckpoint(t, request, 1, false)
			return training.Observation{}, context.Canceled
		case 2:
			if request.Resume == nil || request.Resume.Step != 3 {
				return training.Observation{}, fmt.Errorf("resume point = %+v", request.Resume)
			}
			if got := checkpointSteps(request.Resume.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3}) {
				return training.Observation{}, fmt.Errorf("resume checkpoints = %v", got)
			}
			return finalRetentionObservation(t, request, 3, 192, request.Resume.Checkpoints), nil
		default:
			return training.Observation{}, fmt.Errorf("unexpected attempt %d", attempts)
		}
	})
	builder := retentionBuilder(root, backend)
	if _, err := builder.Initialize("prune-missed-event", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	prepared := preparedFixture(t, retentionStage("pretrain", 3, &keep))
	if _, err := builder.Train(context.Background(), "prune-missed-event", prepared); !errors.Is(err, context.Canceled) {
		t.Fatalf("first Train error = %v", err)
	}
	interrupted, err := Inspect(root, "prune-missed-event")
	if err != nil {
		t.Fatal(err)
	}
	// The missed prune event leaves the dead step in durable progress; resume must skip it.
	if got := checkpointSteps(interrupted.Runs[0].Progress.Checkpoints); !reflect.DeepEqual(got, []int64{1, 2, 3}) {
		t.Fatalf("durable progress checkpoints = %v", got)
	}
	if got := checkpointSteps(interrupted.Model.Runs[0].Resume.Checkpoints); !reflect.DeepEqual(got, []int64{1, 2, 3}) {
		t.Fatalf("durable resume checkpoints = %v", got)
	}
	completed, err := builder.Train(context.Background(), "prune-missed-event", prepared)
	if err != nil {
		t.Fatalf("resume after missed prune event failed: %v", err)
	}
	if attempts != 2 || completed.Runs[0].State != RunComplete {
		t.Fatalf("attempts = %d, run = %+v", attempts, completed.Runs[0])
	}
	if got := checkpointSteps(completed.Runs[0].Observation.Checkpoints); !reflect.DeepEqual(got, []int64{2, 3}) {
		t.Fatalf("completed retained checkpoints = %v", got)
	}
}

func TestPersistenceFailureStopsWorkerBeforePrune(t *testing.T) {
	root := t.TempDir()
	keep := int64(1)
	backend := backendFunc(func(ctx context.Context, request training.Request) (training.Observation, error) {
		if request.Resume != nil {
			return training.Observation{}, fmt.Errorf("unexpected resume: %+v", request.Resume)
		}
		telemetryPath := filepath.Join(filepath.Dir(request.ArtifactDirectory), TelemetryFilename)
		checkpoints := make([]training.Checkpoint, 0, 3)
		for step := int64(1); step <= 3; step++ {
			checkpoints = append(checkpoints, emitRetentionCheckpoint(t, request, step, step*64))
			if step == 1 {
				// Corrupt the telemetry header so the next append fails deterministically.
				if err := os.WriteFile(telemetryPath, []byte("corrupt telemetry header\n"), 0o644); err != nil {
					return training.Observation{}, err
				}
			}
			if err := ctx.Err(); err != nil {
				// A cancelled worker stops before it can prune past durable state.
				return training.Observation{}, err
			}
			if step == 3 {
				pruneRetentionCheckpoint(t, request, 1, true)
				checkpoints = checkpoints[1:]
			}
		}
		return finalRetentionObservation(t, request, 3, 192, checkpoints), nil
	})
	builder := retentionBuilder(root, backend)
	if _, err := builder.Initialize("persist-failure", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	_, err := builder.Train(context.Background(), "persist-failure", preparedFixture(t, retentionStage("pretrain", 3, &keep)))
	if err == nil || !strings.Contains(err.Error(), "persist training progress") {
		t.Fatalf("Train error = %v", err)
	}
	inspected, err := Inspect(root, "persist-failure")
	if err != nil {
		t.Fatalf("Inspect after persistence failure: %v", err)
	}
	if len(inspected.Runs) != 1 || inspected.Runs[0].Progress == nil {
		t.Fatalf("inspected runs = %+v", inspected.Runs)
	}
	if got := checkpointSteps(inspected.Runs[0].Progress.Checkpoints); !reflect.DeepEqual(got, []int64{1}) {
		t.Fatalf("durable progress checkpoints = %v", got)
	}
	newest := inspected.Runs[0].Progress.Checkpoints[len(inspected.Runs[0].Progress.Checkpoints)-1]
	runDirectory := filepath.Join(inspected.Path, "runs", runDirectoryName(inspected.Model.Runs[0]))
	for _, artifact := range newest.Artifacts {
		if _, err := os.Stat(filepath.Join(runDirectory, filepath.FromSlash(artifact.Path))); err != nil {
			t.Fatalf("newest durable checkpoint artifact %s: %v", artifact.Path, err)
		}
	}
}

func TestPruneEventForNewestDurableCheckpointFails(t *testing.T) {
	root := t.TempDir()
	keep := int64(2)
	backend := backendFunc(func(_ context.Context, request training.Request) (training.Observation, error) {
		emitRetentionCheckpoint(t, request, 1, 64)
		emitRetentionCheckpoint(t, request, 2, 128)
		request.Report(training.Event{Kind: "checkpoint_pruned", Message: "checkpoint step 2 pruned", Step: 2, FreedBytes: 42})
		return finalRetentionObservation(t, request, 2, 128, []training.Checkpoint{{Step: 1}}), nil
	})
	builder := retentionBuilder(root, backend)
	if _, err := builder.Initialize("prune-newest", testArchitecture()); err != nil {
		t.Fatal(err)
	}
	_, err := builder.Train(context.Background(), "prune-newest", preparedFixture(t, retentionStage("pretrain", 2, &keep)))
	if err == nil || !strings.Contains(err.Error(), "newest durable checkpoint step 2") {
		t.Fatalf("Train error = %v", err)
	}
}
