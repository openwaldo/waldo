// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestCrossEntropyChunkTokensValidationAndSerialization(t *testing.T) {
	base := func(chunk int64) Parameters {
		return Parameters{
			Steps:                   10,
			BatchSize:               4,
			SequenceLength:          32,
			LearningRate:            1e-3,
			CrossEntropyChunkTokens: chunk,
		}
	}

	omitted, err := ResolveParameters(base(0))
	if err != nil {
		t.Fatalf("default cross_entropy_chunk_tokens=0 failed: %v", err)
	}
	if omitted.CrossEntropyChunkTokens != 0 {
		t.Fatalf("omitted CrossEntropyChunkTokens = %d, want 0", omitted.CrossEntropyChunkTokens)
	}
	raw, err := json.Marshal(omitted)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "cross_entropy_chunk_tokens") {
		t.Fatalf("zero cross_entropy_chunk_tokens must be omitted from legacy ResolvedParameters JSON: %s", raw)
	}

	for _, valid := range []int64{1, 128, 4096, 65536} {
		resolved, err := ResolveParameters(base(valid))
		if err != nil {
			t.Fatalf("cross_entropy_chunk_tokens=%d failed: %v", valid, err)
		}
		if resolved.CrossEntropyChunkTokens != valid {
			t.Fatalf("CrossEntropyChunkTokens = %d, want %d", resolved.CrossEntropyChunkTokens, valid)
		}
	}

	for _, invalid := range []int64{-1, 65537} {
		if _, err := ResolveParameters(base(invalid)); err == nil {
			t.Fatalf("expected error for cross_entropy_chunk_tokens=%d", invalid)
		}
	}
}

func TestChunkedCrossEntropyWorkerRevisionsAndWiring(t *testing.T) {
	if MLXRevision != "builtin-mlx-worker-schema-1-r19" {
		t.Fatalf("MLXRevision = %q, want builtin-mlx-worker-schema-1-r19", MLXRevision)
	}
	if PyTorchRevision != "builtin-pytorch-worker-schema-1-r20" {
		t.Fatalf("PyTorchRevision = %q, want builtin-pytorch-worker-schema-1-r20", PyTorchRevision)
	}
	if TorchTitanRevision != "builtin-torchtitan-worker-schema-1-r33" {
		t.Fatalf("TorchTitanRevision = %q, want builtin-torchtitan-worker-schema-1-r33", TorchTitanRevision)
	}

	ptSource := string(pyTorchWorker)
	for _, needle := range []string{
		`WORKER_REVISION = "` + PyTorchRevision + `"`,
		`TORCHTITAN_REVISION = "` + TorchTitanRevision + `"`,
		`def chunked_cross_entropy_sum(`,
		`def forward_chunked_loss_sum(`,
		`self.cross_entropy_chunk_tokens`,
	} {
		if !strings.Contains(ptSource, needle) {
			t.Fatalf("embedded PyTorch worker missing %q", needle)
		}
	}

	mlxSource := string(mlxWorker)
	for _, needle := range []string{
		`WORKER_REVISION = "` + MLXRevision + `"`,
		`MLX backend does not implement cross_entropy_chunk_tokens`,
	} {
		if !strings.Contains(mlxSource, needle) {
			t.Fatalf("embedded MLX worker missing %q", needle)
		}
	}
}
