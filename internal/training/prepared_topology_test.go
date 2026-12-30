// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"strings"
	"testing"
)

func TestUsesPreparedSequenceStreamGatesOnNormalizedTopology(t *testing.T) {
	tests := []struct {
		name         string
		begin        WorkerBegin
		wantPrepared bool
		wantWorld    int
		wantGPUs     int
	}{
		{
			name:         "node-local multi-node",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal}},
			wantPrepared: true,
			wantWorld:    2,
			wantGPUs:     1,
		},
		{
			name:         "local explicit single node",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: 1, GPUsPerNode: 1, DataPlane: DataPlaneLocal}},
			wantPrepared: true,
			wantWorld:    1,
			wantGPUs:     1,
		},
		{
			name:         "local defaulted single node",
			begin:        WorkerBegin{Parallelism: Parallelism{DataPlane: DataPlaneLocal}},
			wantPrepared: true,
			wantWorld:    1,
			wantGPUs:     1,
		},
		{
			name:         "local multi-node rejected",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneLocal}},
			wantPrepared: false,
			wantWorld:    4,
			wantGPUs:     2,
		},
		{
			name:         "rank-zero legacy",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneRankZero}},
			wantPrepared: false,
			wantWorld:    4,
			wantGPUs:     2,
		},
		{
			name:         "zero-valued fields",
			begin:        WorkerBegin{},
			wantPrepared: false,
			wantWorld:    1,
			wantGPUs:     1,
		},
		{
			name:         "negative world size",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: -2, GPUsPerNode: 1, DataPlane: DataPlaneLocal}},
			wantPrepared: false,
			wantWorld:    -2,
			wantGPUs:     1,
		},
		{
			name:         "legacy single node without data plane",
			begin:        WorkerBegin{Parallelism: Parallelism{WorldSize: 1}},
			wantPrepared: true,
			wantWorld:    1,
			wantGPUs:     1,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			if got := usesPreparedSequenceStream(test.begin); got != test.wantPrepared {
				t.Fatalf("usesPreparedSequenceStream() = %t, want %t", got, test.wantPrepared)
			}
			worldSize, gpusPerNode := preparedStreamTopology(test.begin)
			if worldSize != test.wantWorld || gpusPerNode != test.wantGPUs {
				t.Fatalf("preparedStreamTopology() = (%d, %d), want (%d, %d)", worldSize, gpusPerNode, test.wantWorld, test.wantGPUs)
			}
		})
	}
}

func TestParallelismValidateRejectsInvalidPreparedTopology(t *testing.T) {
	validData := func(worldSize, nodes, gpusPerNode int, dataPlane string) (Parallelism, Execution) {
		plan := Parallelism{
			Requested: ParallelismData, Strategy: ParallelismData,
			WorldSize: worldSize, Nodes: nodes, GPUsPerNode: gpusPerNode,
			CompleteModelCopies: worldSize, GPUsSharingEachModelCopy: 1,
			DataPlane: dataPlane,
		}
		execution := Execution{WorldSize: worldSize, Nodes: nodes}
		return plan, execution
	}
	nodeLocalPlan, nodeLocalExecution := validData(4, 2, 2, DataPlaneNodeLocal)
	localPlan, localExecution := validData(1, 1, 1, DataPlaneLocal)
	multiNodeLocalPlan, multiNodeLocalExecution := validData(4, 2, 2, DataPlaneLocal)
	rankZeroPlan, rankZeroExecution := validData(2, 1, 2, DataPlaneRankZero)
	tests := []struct {
		name         string
		plan         Parallelism
		execution    Execution
		wantErrorSub string
	}{
		{name: "node-local multi-node", plan: nodeLocalPlan, execution: nodeLocalExecution},
		{name: "local explicit single node", plan: localPlan, execution: localExecution},
		{name: "local multi-node rejected", plan: multiNodeLocalPlan, execution: multiNodeLocalExecution, wantErrorSub: "local training data plane"},
		{name: "rank-zero legacy", plan: rankZeroPlan, execution: rankZeroExecution},
		{name: "zero-valued fields", plan: Parallelism{}, execution: Execution{}},
		{
			name:         "negative world size",
			plan:         Parallelism{Strategy: ParallelismData, Requested: ParallelismData, WorldSize: -1, Nodes: 1, GPUsPerNode: 1, CompleteModelCopies: 1, GPUsSharingEachModelCopy: 1, DataPlane: DataPlaneLocal},
			execution:    Execution{WorldSize: -1, Nodes: 1},
			wantErrorSub: "negative",
		},
		{
			name:         "negative world size without strategy",
			plan:         Parallelism{WorldSize: -1},
			execution:    Execution{},
			wantErrorSub: "negative",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			err := test.plan.Validate(test.execution)
			if test.wantErrorSub == "" {
				if err != nil {
					t.Fatalf("Validate() error = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.wantErrorSub) {
				t.Fatalf("Validate() error = %v, want substring %q", err, test.wantErrorSub)
			}
		})
	}
}
