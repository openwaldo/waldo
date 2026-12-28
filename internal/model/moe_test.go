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

func sampleMoEArchitecture() Architecture {
	// Kvasir v3 CC-600M style Sparse-MoE geometry: 16L, dense L0 + 15 MoE layers.
	return Architecture{
		Family:           "decoder-transformer",
		ContextTokens:    4096,
		VocabularySize:   50259,
		HiddenSize:       1024,
		IntermediateSize: 2816,
		Layers:           16,
		AttentionHeads:   16,
		KeyValueHeads:    4,
		TieEmbeddings:    false,
		QKNormalization:  true,
		Initialization:   "depth-scaled",
		ParameterDType:   "bfloat16",
		Tokenizer: Tokenizer{
			Name:     "tiktoken/r50k_base",
			Revision: training.TiktokenR50KRevision,
		},
		MoE: &MoEArchitecture{
			FirstKDenseReplace:           1,
			NumExperts:                   16,
			ExpertsPerTok:                2,
			MoEIntermediateSize:          1024,
			SharedExperts:                1,
			SharedExpertIntermediateSize: 1024,
			RouterActivation:             "sigmoid",
			RouterRenorm:                 true,
			RouterUseBias:                true,
			RouterAuxLossCoef:            0.0,
			RouterZLossCoef:              0.001,
			CapacityFactor:               0.0,
		},
	}
}

func TestMoEArchitectureValidation(t *testing.T) {
	valid := sampleMoEArchitecture()
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid MoE architecture failed: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*MoEArchitecture)
		substr string
	}{
		{"too-few-experts", func(m *MoEArchitecture) { m.NumExperts = 1 }, "num_experts"},
		{"top-k-zero", func(m *MoEArchitecture) { m.ExpertsPerTok = 0 }, "experts_per_tok"},
		{"top-k-exceeds-experts", func(m *MoEArchitecture) { m.ExpertsPerTok = 17 }, "experts_per_tok"},
		{"zero-moe-intermediate", func(m *MoEArchitecture) { m.MoEIntermediateSize = 0 }, "moe_intermediate_size"},
		{"dense-replace-all-layers", func(m *MoEArchitecture) { m.FirstKDenseReplace = 16 }, "first_k_dense_replace"},
		{"shared-missing-width", func(m *MoEArchitecture) { m.SharedExperts = 1; m.SharedExpertIntermediateSize = 0 }, "shared_expert_intermediate_size"},
		{"shared-width-without-experts", func(m *MoEArchitecture) { m.SharedExperts = 0; m.SharedExpertIntermediateSize = 512 }, "shared_experts"},
		{"shared-gate-without-experts", func(m *MoEArchitecture) { m.SharedExperts = 0; m.SharedExpertIntermediateSize = 0; m.SharedExpertGate = true }, "shared_expert_gate"},
		{"bad-router-activation", func(m *MoEArchitecture) { m.RouterActivation = "relu" }, "router_activation"},
		{"negative-z-loss", func(m *MoEArchitecture) { m.RouterZLossCoef = -0.1 }, "router_z_loss_coef"},
		{"nan-aux-loss", func(m *MoEArchitecture) { m.RouterAuxLossCoef = math.NaN() }, "router_aux_loss_coef"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			arch := sampleMoEArchitecture()
			tc.mutate(arch.MoE)
			if err := arch.Validate(); err == nil || !strings.Contains(err.Error(), tc.substr) {
				t.Fatalf("error = %v, want substring %q", err, tc.substr)
			}
		})
	}
}

func TestMoEParameterAccountingAndActiveFLOPForecast(t *testing.T) {
	moeArch := sampleMoEArchitecture()
	forecast, err := moeArch.Forecast()
	if err != nil {
		t.Fatalf("MoE Forecast failed: %v", err)
	}
	if forecast.ActiveParametersPerToken == 0 || forecast.TrainableParameters != forecast.ApproximateParameters {
		t.Fatalf("unexpected MoE forecast counts: %+v", forecast)
	}
	if forecast.ActiveParametersPerToken >= forecast.ApproximateParameters {
		t.Fatalf("active params %d must be strictly less than total params %d", forecast.ActiveParametersPerToken, forecast.ApproximateParameters)
	}

	fitness, err := AnalyzeArchitecture(moeArch)
	if err != nil {
		t.Fatalf("AnalyzeArchitecture(MoE) failed: %v", err)
	}
	if fitness.TotalParameters != forecast.ApproximateParameters || fitness.ActiveParametersPerToken != forecast.ActiveParametersPerToken {
		t.Fatalf("fitness counts mismatch: fitness=%+v forecast=%+v", fitness, forecast)
	}
	if fitness.AttentionParameters+fitness.MLPParameters+fitness.OtherParameters != fitness.NonEmbeddingParameters {
		t.Fatalf("MoE decomposition does not sum to non-embedding parameters: %+v", fitness)
	}
	if fitness.RouterParameters == 0 || fitness.RoutedExpertParameters == 0 || fitness.SharedExpertParameters == 0 {
		t.Fatalf("expected non-zero router/routed/shared parameter counts: %+v", fitness)
	}

	compose := validCompose()
	compose.Architecture = moeArch
	compose.Stages[0].Parameters.SequenceLength = 2048
	compose.Stages[0].Parameters.BatchSize = 8
	compose.Stages[0].Parameters.Steps = 100
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatalf("ForecastCompose(MoE) failed: %v", err)
	}
	expectedFLOPs := 6 * float64(forecast.ActiveParametersPerToken) * float64(report.PlannedTokens)
	if math.Abs(report.TrainingFLOPs-expectedFLOPs) > 1e-3 {
		t.Fatalf("MoE TrainingFLOPs = %g, want 6*N_active*D = %g", report.TrainingFLOPs, expectedFLOPs)
	}
	if report.Fitness.Memory.ParameterBytes != forecast.ParameterBytes {
		t.Fatalf("MoE memory must use total parameters: got %d, want %d", report.Fitness.Memory.ParameterBytes, forecast.ParameterBytes)
	}
	if report.ActiveParametersPerToken != forecast.ActiveParametersPerToken || report.TrainableParameters != forecast.ApproximateParameters {
		t.Fatalf("ResourceForecast missing active/trainable counts: %+v", report)
	}
}

func TestMoEA3BClassSharedExpertAccountingAndMemoryVsFLOPSplit(t *testing.T) {
	// Qwen-family A3B-class geometry (~35B total / ~3B active, 40L, 256 routed experts, top-8, 1 shared expert).
	makeA3B := func(sharedExperts, sharedWidth uint64) Architecture {
		return Architecture{
			Family:           "decoder-transformer",
			ContextTokens:    4096,
			VocabularySize:   151936,
			HiddenSize:       2048,
			IntermediateSize: 6144,
			Layers:           40,
			AttentionHeads:   16,
			KeyValueHeads:    4,
			TieEmbeddings:    false,
			QKNormalization:  true,
			Initialization:   "depth-scaled",
			ParameterDType:   "bfloat16",
			Tokenizer: Tokenizer{
				Name:     "tiktoken/r50k_base",
				Revision: training.TiktokenR50KRevision,
			},
			MoE: &MoEArchitecture{
				FirstKDenseReplace:           0,
				NumExperts:                   256,
				ExpertsPerTok:                8,
				MoEIntermediateSize:          512,
				SharedExperts:                sharedExperts,
				SharedExpertIntermediateSize: sharedWidth,
				RouterActivation:             "softmax",
				RouterRenorm:                 true,
				RouterUseBias:                false,
				RouterAuxLossCoef:            0.001,
				CapacityFactor:               0.0,
			},
		}
	}

	noShared := makeA3B(0, 0)
	withShared := makeA3B(1, 512)

	fNoShared, err := noShared.Forecast()
	if err != nil {
		t.Fatalf("no-shared A3B forecast failed: %v", err)
	}
	fWithShared, err := withShared.Forecast()
	if err != nil {
		t.Fatalf("shared A3B forecast failed: %v", err)
	}

	// Always-active shared experts must increase BOTH total_parameters (memory) and
	// active_parameters_per_token (compute) by the exact shared SwiGLU weight count.
	expectedSharedParams := uint64(40) * 3 * 2048 * 512
	if got := fWithShared.ApproximateParameters - fNoShared.ApproximateParameters; got != expectedSharedParams {
		t.Fatalf("total param delta for shared expert = %d, want %d", got, expectedSharedParams)
	}
	if got := fWithShared.ActiveParametersPerToken - fNoShared.ActiveParametersPerToken; got != expectedSharedParams {
		t.Fatalf("active param delta for shared expert = %d, want %d", got, expectedSharedParams)
	}

	fit, err := AnalyzeArchitecture(withShared)
	if err != nil {
		t.Fatalf("AnalyzeArchitecture(A3B) failed: %v", err)
	}
	if fit.SharedExpertParameters != expectedSharedParams {
		t.Fatalf("SharedExpertParameters = %d, want %d", fit.SharedExpertParameters, expectedSharedParams)
	}

	compose := validCompose()
	compose.Architecture = withShared
	compose.Stages[0].Parameters.SequenceLength = 2048
	compose.Stages[0].Parameters.BatchSize = 4
	compose.Stages[0].Parameters.Steps = 10
	report, err := ForecastCompose(compose)
	if err != nil {
		t.Fatalf("ForecastCompose(A3B) failed: %v", err)
	}

	// On A3B-class MoE, total parameter memory must reflect ~34B params while training FLOPs
	// reflect ~2-3B active params (an order-of-magnitude separation critical for unified memory).
	ratio := float64(report.ApproximateParameters) / float64(report.ActiveParametersPerToken)
	if ratio < 10.0 {
		t.Fatalf("expected >=10x total-vs-active separation on A3B-class MoE, got %.2fx (total=%d active=%d)", ratio, report.ApproximateParameters, report.ActiveParametersPerToken)
	}
	if report.Fitness.Memory.ParameterBytes != fWithShared.ParameterBytes {
		t.Fatalf("A3B memory bytes = %d, want total-param bytes %d", report.Fitness.Memory.ParameterBytes, fWithShared.ParameterBytes)
	}
	wantFLOPs := 6 * float64(fWithShared.ActiveParametersPerToken) * float64(report.PlannedTokens)
	if math.Abs(report.TrainingFLOPs-wantFLOPs) > 1e-3 {
		t.Fatalf("A3B TrainingFLOPs = %g, want active-param FLOPs %g", report.TrainingFLOPs, wantFLOPs)
	}

	// Qwen-style gated shared expert (`shared_expert_gate: true`) adds hidden_size gate weights
	// per shared expert per MoE layer to both total and active parameters, plus 2*h forward FLOPs/layer.
	gated := makeA3B(1, 512)
	gated.MoE.SharedExpertGate = true
	fGated, err := gated.Forecast()
	if err != nil {
		t.Fatalf("gated A3B forecast failed: %v", err)
	}
	expectedGateParams := uint64(40) * 1 * 2048
	if got := fGated.ApproximateParameters - fWithShared.ApproximateParameters; got != expectedGateParams {
		t.Fatalf("shared_expert_gate total param delta = %d, want %d", got, expectedGateParams)
	}
	if got := fGated.ActiveParametersPerToken - fWithShared.ActiveParametersPerToken; got != expectedGateParams {
		t.Fatalf("shared_expert_gate active param delta = %d, want %d", got, expectedGateParams)
	}
	fitGated, err := AnalyzeArchitecture(gated)
	if err != nil {
		t.Fatalf("AnalyzeArchitecture(gated A3B) failed: %v", err)
	}
	if fitGated.SharedExpertParameters != expectedSharedParams+expectedGateParams {
		t.Fatalf("gated SharedExpertParameters = %d, want %d", fitGated.SharedExpertParameters, expectedSharedParams+expectedGateParams)
	}
	composeGated := validCompose()
	composeGated.Architecture = gated
	composeGated.Stages[0].Parameters.SequenceLength = 2048
	composeGated.Stages[0].Parameters.BatchSize = 4
	composeGated.Stages[0].Parameters.Steps = 10
	reportGated, err := ForecastCompose(composeGated)
	if err != nil {
		t.Fatalf("ForecastCompose(gated A3B) failed: %v", err)
	}
	expectedGateFLOPsPerTok := 3.0 * 40.0 * 2.0 * 2048.0
	gotGateFLOPsDelta := reportGated.Fitness.Compute.ArchitectureAwareFLOPsPerToken - report.Fitness.Compute.ArchitectureAwareFLOPsPerToken
	if math.Abs(gotGateFLOPsDelta-expectedGateFLOPsPerTok) > 1e-3 {
		t.Fatalf("shared_expert_gate FLOPs/tok delta = %g, want %g", gotGateFLOPsDelta, expectedGateFLOPsPerTok)
	}
}

func TestDenseArchitectureOmitsMoEFields(t *testing.T) {
	compose := validCompose()
	forecast, err := compose.Architecture.Forecast()
	if err != nil {
		t.Fatal(err)
	}
	if forecast.ActiveParametersPerToken != 0 || forecast.TrainableParameters != 0 {
		t.Fatalf("dense forecast should leave MoE-specific fields zero for backward compatibility: %+v", forecast)
	}
}

func TestValidateBackendObservationRoutingTelemetry(t *testing.T) {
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
	planned := PlannedStage{PlannedTokens: 64, Parameters: training.Parameters{Steps: 4}}
	ptr := func(v float64) *float64 { return &v }
	obs := training.Observation{
		Steps:          4,
		ConsumedTokens: 64,
		Routing: &training.RoutingTelemetry{
			ExpertUtilization:     ptr(1.0),
			RouterEntropy:         ptr(0.968),
			MinLayerRouterEntropy: ptr(0.915),
			LoadBalanceCV:         ptr(0.12),
			RouterAuxLoss:         ptr(0.0),
			DroppedTokenFraction:  ptr(0.0),
		},
		Artifacts: []training.Artifact{{
			Path:   "artifacts/model.safetensors",
			SHA256: hex.EncodeToString(sum[:]),
			Bytes:  int64(len(payload)),
		}},
	}
	if err := validateBackendObservation(dir, planned, obs); err != nil {
		t.Fatalf("valid routing observation failed: %v", err)
	}

	obs.Routing.MinLayerRouterEntropy = ptr(0.99)
	if err := validateBackendObservation(dir, planned, obs); err == nil || !strings.Contains(err.Error(), "min_layer_router_entropy") {
		t.Fatalf("expected min_layer_router_entropy > router_entropy error, got %v", err)
	}
}
