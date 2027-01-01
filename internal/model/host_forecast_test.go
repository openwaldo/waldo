// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

func TestAssessComposeHostUsesResolvedAcceleratorAndCatalogEstimate(t *testing.T) {
	compose := validCompose()
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatal(err)
	}
	execution := training.Execution{
		Backend:      training.Identity{Name: training.BackendPyTorch, Revision: "pytorch-v1"},
		Host:         training.Host{OS: "linux", Architecture: "amd64"},
		Accelerators: []training.Accelerator{{Manufacturer: "NVIDIA", Model: "H100 SXM", MemoryBytes: 80 << 30}},
		Nodes:        1, WorldSize: 1,
	}
	assessment, err := AssessComposeHost(compose, report, execution, 256<<30)
	if err != nil {
		t.Fatal(err)
	}
	if !assessment.Ready || assessment.Reason != "" || assessment.RequiredMemory == 0 || assessment.AvailableMemory != 80<<30 || assessment.ApproximateSeconds == nil || assessment.EstimateSource != "catalog" {
		t.Fatalf("assessment = %+v", assessment)
	}
}

func TestAssessComposeHostExplainsInsufficientCPUMemory(t *testing.T) {
	compose := validCompose()
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatal(err)
	}
	execution := training.Execution{
		Backend: training.Identity{Name: training.BackendPyTorch, Revision: "pytorch-v1"},
		Host:    training.Host{OS: "linux", Architecture: "amd64"}, Nodes: 1, WorldSize: 1,
	}
	assessment, err := AssessComposeHost(compose, report, execution, 1<<30)
	if err != nil {
		t.Fatal(err)
	}
	if assessment.Ready || assessment.Reason == "" || assessment.Recommendation == "" || assessment.AvailableMemory != 1<<30 || assessment.RequiredMemory == 0 {
		t.Fatalf("assessment = %+v", assessment)
	}
}

func TestAssessComposeHostDoesNotTreatFakeBackendAsReady(t *testing.T) {
	compose := validCompose()
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatal(err)
	}
	assessment, err := AssessComposeHost(compose, report, training.Execution{
		Backend: training.Identity{Name: training.BackendFake, Revision: "fake-v1"},
		Host:    training.Host{OS: "linux", Architecture: "amd64"}, Nodes: 1, WorldSize: 1,
	}, 256<<30)
	if err != nil {
		t.Fatal(err)
	}
	if assessment.Ready || assessment.Reason == "" {
		t.Fatalf("assessment = %+v", assessment)
	}
}

func TestAssessComposeHostUsesResolvedModelSharing(t *testing.T) {
	preset, err := PresetByName("1b")
	if err != nil {
		t.Fatal(err)
	}
	compose := validCompose()
	compose.Architecture = preset.Architecture
	compose.Stages[0].Parameters.BatchSize = 8
	compose.Stages[0].Parameters.SequenceLength = 2048
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatal(err)
	}
	const ranks = 4
	// Two sequences per rank for every placement. Only model state sharing changes.
	workspace := report.Fitness.Memory.ActivationAndLogitsBytes / ranks
	for _, tc := range []struct {
		strategy       string
		nodes, sharing int
		memory         uint64
		ready          bool
	}{
		{training.ParallelismData, 1, 1, 32 << 30, false},
		{training.ParallelismHybridSharded, 2, 2, 24 << 30, false},
		{training.ParallelismFullySharded, 1, 4, 24 << 30, true},
	} {
		t.Run(tc.strategy, func(t *testing.T) {
			execution := training.Execution{
				Backend: training.Identity{Name: training.BackendTorchTitan, Revision: training.TorchTitanRevision},
				Nodes:   tc.nodes, WorldSize: ranks,
				Parallelism: training.Parallelism{
					Requested: training.ParallelismAuto, Strategy: tc.strategy,
					WorldSize: ranks, Nodes: tc.nodes, GPUsPerNode: ranks / tc.nodes,
					CompleteModelCopies: ranks / tc.sharing, GPUsSharingEachModelCopy: tc.sharing,
				},
			}
			for range ranks {
				execution.Accelerators = append(execution.Accelerators, training.Accelerator{MemoryBytes: tc.memory})
			}
			if err := execution.Parallelism.Validate(execution); err != nil {
				t.Fatal(err)
			}
			got, err := AssessComposeHost(compose, report, execution, 0)
			if err != nil {
				t.Fatal(err)
			}
			want := report.ApproximateParameters*16/uint64(tc.sharing) + workspace + 4<<30
			if got.RequiredMemory != want || got.Ready != tc.ready {
				t.Fatalf("required=%d ready=%t, want %d and %t", got.RequiredMemory, got.Ready, want, tc.ready)
			}
		})
	}
}

func TestForecastComposeStagePlacement(t *testing.T) {
	const full = training.ParallelismFullySharded
	const data = training.ParallelismData
	const auto = training.ParallelismAuto
	for _, tc := range []struct {
		name        string
		requests    []string
		wantRequest string
		mixed       bool
	}{
		{"explicit", []string{full}, full, false},
		{"uniform", []string{full, full}, full, false},
		{"compatible", []string{"", data}, auto, false},
		{"different", []string{full, auto}, auto, true},
		{"both explicit", []string{data, full}, auto, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := validCompose()
			c.Stages = nil
			for i, request := range tc.requests {
				s := testStage([]string{"first", "second"}[i])
				s.Parameters.Parallelism = request
				c.Stages = append(c.Stages, s)
			}
			builder := Builder{Resolver: training.ResolverFunc(func(ctx context.Context, req training.ResolveRequest) (training.Selection, error) {
				if req.Parallelism != tc.wantRequest {
					t.Errorf("requested %q, want %q", req.Parallelism, tc.wantRequest)
				}
				selection, err := training.FakeResolver().Resolve(ctx, req)
				strategy := req.Parallelism
				if strategy == "" || strategy == auto {
					strategy = data
				}
				selection.Execution.Parallelism = training.Parallelism{
					Requested: req.Parallelism, Strategy: strategy,
					WorldSize: 1, Nodes: 1, GPUsPerNode: 1, CompleteModelCopies: 1, GPUsSharingEachModelCopy: 1,
				}
				return selection, err
			})}
			_, err := builder.ResolveComposeBackend(context.Background(), c)
			if tc.mixed {
				if err == nil || !strings.Contains(err.Error(), "different parallelism strategies") {
					t.Fatalf("mixed placement error = %v", err)
				}
			} else if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestAssessComposeHostChecksEveryStageBatch(t *testing.T) {
	c := validCompose()
	c.Stages[0].Parameters.BatchSize = 8
	c.Stages = append(c.Stages, testStage("second"))
	c.Stages[1].Parameters.BatchSize = 12
	c.Stages[1].Parameters.GradientAccumulation = 2
	report, err := ForecastCompose(c)
	if err != nil {
		t.Fatal(err)
	}
	execution := training.Execution{
		Backend: training.Identity{Name: training.BackendTorchTitan, Revision: training.TorchTitanRevision},
		Nodes:   1, WorldSize: 4,
		Parallelism: training.Parallelism{
			Requested: training.ParallelismAuto, Strategy: training.ParallelismData,
			WorldSize: 4, Nodes: 1, GPUsPerNode: 4, CompleteModelCopies: 4, GPUsSharingEachModelCopy: 1,
		},
	}
	for range execution.WorldSize {
		execution.Accelerators = append(execution.Accelerators, training.Accelerator{MemoryBytes: 80 << 30})
	}
	got, err := AssessComposeHost(c, report, execution, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got.Ready || !strings.Contains(got.Reason, "second") || !strings.Contains(got.Reason, "global micro-batch 6") {
		t.Fatalf("ready=%v reason=%q, want second stage batch rejection", got.Ready, got.Reason)
	}
}
