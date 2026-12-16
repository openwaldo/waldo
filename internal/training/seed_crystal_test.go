// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"math"
	"strings"
	"testing"
)

func TestResolveParametersResidualLRScale(t *testing.T) {
	base := Parameters{
		Steps:          10,
		BatchSize:      4,
		SequenceLength: 32,
		LearningRate:   1e-3,
	}

	resolvedDefault, err := ResolveParameters(base)
	if err != nil {
		t.Fatalf("default residual_lr_scale failed: %v", err)
	}
	if resolvedDefault.Optimizer.ResidualLRScale != "" {
		t.Fatalf("default residual_lr_scale = %q, want empty", resolvedDefault.Optimizer.ResidualLRScale)
	}

	for _, mode := range []string{"depth-matched", "none"} {
		params := base
		params.ResidualLRScale = mode
		resolved, err := ResolveParameters(params)
		if err != nil {
			t.Fatalf("residual_lr_scale %q failed: %v", mode, err)
		}
		if resolved.Optimizer.ResidualLRScale != mode {
			t.Fatalf("resolved residual_lr_scale = %q, want %q", resolved.Optimizer.ResidualLRScale, mode)
		}
	}

	invalid := base
	invalid.ResidualLRScale = "sqrt-width"
	if _, err := ResolveParameters(invalid); err == nil || !strings.Contains(err.Error(), "residual_lr_scale") {
		t.Fatalf("invalid residual_lr_scale error = %v, want residual_lr_scale error", err)
	}
}

func TestEventValidatesOProjEffectiveRank(t *testing.T) {
	rankPtr := func(value float64) *float64 { return &value }

	for _, valid := range []float64{0.01, 0.445, 1.0} {
		event := Event{Kind: "progress", Step: 1, Tokens: 32, OProjEffectiveRank: rankPtr(valid)}
		if err := event.Validate(); err != nil {
			t.Fatalf("valid o_proj_effective_rank %v failed: %v", valid, err)
		}
	}

	for _, invalid := range []float64{-0.1, 0.0, 1.001, math.NaN(), math.Inf(1)} {
		event := Event{Kind: "progress", Step: 1, Tokens: 32, OProjEffectiveRank: rankPtr(invalid)}
		if err := event.Validate(); err == nil || !strings.Contains(err.Error(), "o_proj_effective_rank") {
			t.Fatalf("invalid o_proj_effective_rank %v error = %v", invalid, err)
		}
	}
}
