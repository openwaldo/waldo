// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model"
)

func TestWriteModelForecastMoEPerLayerWeightsAndDensePreserved(t *testing.T) {
	// Exact 2-layer MoE fixture from PR #61 review:
	// h=64, i=192, vocab=259 tied, 4Q/2KV, 8 routed experts width 32 top-2, 1 gated shared expert width 32.
	moeArch := model.Architecture{
		Family:           "decoder-transformer",
		VocabularySize:   259,
		ContextTokens:    64,
		Layers:           2,
		HiddenSize:       64,
		IntermediateSize: 192,
		AttentionHeads:   4,
		KeyValueHeads:    2,
		TieEmbeddings:    true,
		Tokenizer:        model.Tokenizer{Name: "byte", Revision: "utf8-byte-v1"},
		MoE: &model.MoEArchitecture{
			NumExperts:                   8,
			ExpertsPerTok:                2,
			MoEIntermediateSize:          32,
			SharedExperts:                1,
			SharedExpertIntermediateSize: 32,
			SharedExpertGate:             true,
		},
	}
	forecast, err := moeArch.Forecast()
	if err != nil {
		t.Fatalf("moeArch.Forecast() error = %v", err)
	}
	if forecast.ApproximateParameters != 153216 {
		t.Fatalf("total params = %d, want 153216", forecast.ApproximateParameters)
	}
	if forecast.ActiveParametersPerToken != 79488 {
		t.Fatalf("active params = %d, want 79488", forecast.ActiveParametersPerToken)
	}
	fitness, err := model.AnalyzeArchitecture(moeArch)
	if err != nil {
		t.Fatalf("AnalyzeArchitecture(moeArch) error = %v", err)
	}

	var buf bytes.Buffer
	writeModelForecast(&buf, model.ResourceForecast{
		ApproximateParameters: forecast.ApproximateParameters,
		Fitness:               model.FitnessAnalysis{Architecture: fitness},
	}, model.HostForecast{
		Ready:  false,
		Reason: "PyTorch backend does not yet support architecture.moe execution (planned for W3; ADR 0092); forecasting remains available",
	}, false, &moeArch)
	out := buf.String()

	if !strings.Contains(out, "ACTIVE:") || !strings.Contains(out, "79,488") {
		t.Fatalf("expected active params 79,488 in text forecast, got:\n%s", out)
	}
	if !strings.Contains(out, "55,360") || !strings.Contains(out, "per MoE layer") {
		t.Fatalf("expected MoE per-layer MLP weight 55,360 in text forecast, got:\n%s", out)
	}
	if strings.Contains(out, "36,864") {
		t.Fatalf("text forecast must not show dense 36,864 MLP weights for 0-dense-layer MoE:\n%s", out)
	}

	// Dense architecture keeps exact legacy text lines (no ACTIVE line, dense SwiGLU MLP line).
	denseArch := moeArch
	denseArch.MoE = nil
	dForecast, err := denseArch.Forecast()
	if err != nil {
		t.Fatalf("denseArch.Forecast() error = %v", err)
	}
	dFitness, err := model.AnalyzeArchitecture(denseArch)
	if err != nil {
		t.Fatalf("AnalyzeArchitecture(denseArch) error = %v", err)
	}
	var dbuf bytes.Buffer
	writeModelForecast(&dbuf, model.ResourceForecast{
		ApproximateParameters: dForecast.ApproximateParameters,
		Fitness:               model.FitnessAnalysis{Architecture: dFitness},
	}, model.HostForecast{Ready: true}, false, &denseArch)
	dout := dbuf.String()
	if strings.Contains(dout, "ACTIVE:") {
		t.Fatalf("dense text forecast should omit ACTIVE line:\n%s", dout)
	}
	if !strings.Contains(dout, "MLP:         36.9K (36,864) per layer (SwiGLU gate + up + down)") && !strings.Contains(dout, "36,864) per layer (SwiGLU gate + up + down)") {
		t.Fatalf("dense text forecast lost exact SwiGLU MLP line:\n%s", dout)
	}
}
