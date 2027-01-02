// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestResidualLRScaleParameterValidationAndSerialization(t *testing.T) {
	base := func(scale string) Parameters {
		return Parameters{
			Steps:           10,
			BatchSize:       4,
			SequenceLength:  32,
			LearningRate:    1e-3,
			Optimizer:       "adamw",
			ResidualLRScale: scale,
		}
	}

	omitted, err := ResolveParameters(base(""))
	if err != nil {
		t.Fatalf("omitted residual_lr_scale failed: %v", err)
	}
	if omitted.Optimizer.ResidualLRScale != "" {
		t.Fatalf("omitted residual_lr_scale = %q, want empty", omitted.Optimizer.ResidualLRScale)
	}
	rawOmitted, err := json.Marshal(omitted.Optimizer)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rawOmitted), "residual_lr_scale") {
		t.Fatalf("omitted residual_lr_scale must not change legacy optimizer JSON: %s", rawOmitted)
	}

	for _, allowed := range []string{"depth-matched", "none"} {
		resolved, err := ResolveParameters(base(allowed))
		if err != nil {
			t.Fatalf("residual_lr_scale=%q failed: %v", allowed, err)
		}
		if resolved.Optimizer.ResidualLRScale != allowed {
			t.Fatalf("resolved.Optimizer.ResidualLRScale = %q, want %q", resolved.Optimizer.ResidualLRScale, allowed)
		}
	}

	if _, err := ResolveParameters(base("invalid-mode")); err == nil {
		t.Fatalf("expected error for unsupported residual_lr_scale")
	}
}

func TestDepthScaledResidualLRWorkerRevisionsMatchEmbeddedWorkers(t *testing.T) {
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
		`def resolve_residual_lr_scale(`,
		`def build_optimizer_param_groups(`,
		`def _adapt_optimizer_for_legacy_checkpoint(`,
		`group["lr"] = current_learning_rate * float(group.get("lr_scale", 1.0))`,
	} {
		if !strings.Contains(ptSource, needle) {
			t.Fatalf("embedded PyTorch worker missing %q", needle)
		}
	}

	mlxSource := string(mlxWorker)
	for _, needle := range []string{
		`WORKER_REVISION = "` + MLXRevision + `"`,
		`def resolve_residual_lr_scale(`,
		`def is_legacy_mlx_flat_optimizer_state(`,
		`class DepthScaledAdamW:`,
	} {
		if !strings.Contains(mlxSource, needle) {
			t.Fatalf("embedded MLX worker missing %q", needle)
		}
	}
}
