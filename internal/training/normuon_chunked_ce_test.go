// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/pytorchruntime"
)

func TestResolveParametersAcceptsNorMuonAndChunkedCE(t *testing.T) {
	base := Parameters{
		Steps:          10,
		BatchSize:      4,
		SequenceLength: 32,
		LearningRate:   1e-3,
		Seed:           7,
	}

	resolvedDefault, err := ResolveParameters(base)
	if err != nil {
		t.Fatalf("default resolve failed: %v", err)
	}
	if resolvedDefault.CrossEntropyChunkTokens != 0 {
		t.Fatalf("default cross_entropy_chunk_tokens = %d, want 0", resolvedDefault.CrossEntropyChunkTokens)
	}
	encodedDefault, err := json.Marshal(resolvedDefault)
	if err != nil {
		t.Fatalf("marshal default failed: %v", err)
	}
	if strings.Contains(string(encodedDefault), "cross_entropy_chunk_tokens") {
		t.Fatalf("default resolved parameters should omit zero cross_entropy_chunk_tokens: %s", encodedDefault)
	}

	for _, optimizer := range []string{"normuon-adamw", "normuon-8bit-adamw"} {
		params := base
		params.Optimizer = optimizer
		params.CrossEntropyChunkTokens = 1024
		resolved, err := ResolveParameters(params)
		if err != nil {
			t.Fatalf("optimizer %q resolve failed: %v", optimizer, err)
		}
		if resolved.Optimizer.Name != optimizer {
			t.Fatalf("resolved optimizer = %q, want %q", resolved.Optimizer.Name, optimizer)
		}
		if resolved.CrossEntropyChunkTokens != 1024 {
			t.Fatalf("resolved cross_entropy_chunk_tokens = %d, want 1024", resolved.CrossEntropyChunkTokens)
		}
		encoded, err := json.Marshal(resolved)
		if err != nil {
			t.Fatalf("marshal resolved failed: %v", err)
		}
		if !strings.Contains(string(encoded), `"cross_entropy_chunk_tokens":1024`) {
			t.Fatalf("encoded resolved parameters missing cross_entropy_chunk_tokens: %s", encoded)
		}
	}

	for _, invalidChunk := range []int64{-1, 65537} {
		params := base
		params.CrossEntropyChunkTokens = invalidChunk
		if _, err := ResolveParameters(params); err == nil || !strings.Contains(err.Error(), "cross_entropy_chunk_tokens") {
			t.Fatalf("invalid cross_entropy_chunk_tokens %d error = %v, want cross_entropy_chunk_tokens error", invalidChunk, err)
		}
	}
}

func TestPyTorchWorkerPinsNorMuonAndChunkedCEContract(t *testing.T) {
	source := pytorchruntime.WithModel(pyTorchWorker)
	for _, expected := range []string{
		`POLAR_EXPRESS_COEFFS`,
		`def quantize_blockwise_int8`,
		`def dequantize_blockwise_int8`,
		`def polar_express_orthogonalize`,
		`def assert_no_hidden_adamw`,
		`class NorMuonAdamW(torch.optim.Optimizer)`,
		`elif optimizer_parameters["name"] in ("normuon-adamw", "normuon-8bit-adamw"):`,
		`assert_no_hidden_adamw(self.model, self.optimizer)`,
		`def forward_hidden(self, tokens):`,
		`def output_head(self, value):`,
		`def chunked_cross_entropy_sum(self, hidden, targets, mask, chunk_tokens):`,
		`def forward_chunked_loss_sum(self, model, tokens, targets, mask, mixed_precision=True, compiled=True):`,
		`if self.cross_entropy_chunk_tokens > 0:`,
	} {
		if !strings.Contains(source, expected) {
			t.Fatalf("composed PyTorch worker omits ADR 0094 contract %q", expected)
		}
	}

	mlxSource := string(mlxWorker)
	if !strings.Contains(mlxSource, `MLX backend does not implement cross_entropy_chunk_tokens`) {
		t.Fatal("MLX worker does not fail closed on cross_entropy_chunk_tokens")
	}
}
