// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

func TestResolversRejectSparseMoEUntilW3(t *testing.T) {
	moeArch := json.RawMessage(`{
		"family": "decoder-transformer",
		"vocabulary_size": 259,
		"context_tokens": 64,
		"layers": 2,
		"hidden_size": 64,
		"intermediate_size": 192,
		"attention_heads": 4,
		"key_value_heads": 2,
		"tie_embeddings": true,
		"tokenizer": {"name": "byte", "revision": "utf8-byte-v1"},
		"moe": {
			"num_experts": 8,
			"experts_per_tok": 2,
			"moe_intermediate_size": 32,
			"shared_experts": 1,
			"shared_expert_intermediate_size": 32,
			"shared_expert_gate": true
		}
	}`)
	req := ResolveRequest{Architecture: moeArch, Objectives: []string{"causal-language-modeling"}}

	cases := []struct {
		name     string
		resolver Resolver
	}{
		{
			name: "mlx",
			resolver: MLXResolver{
				OS:         "darwin",
				Arch:       "arm64",
				Candidates: []string{"python3"},
				Probe: func(context.Context, string) (mlxProbe, error) {
					t.Fatal("MLX probe should not run for unsupported architecture.moe")
					return mlxProbe{}, nil
				},
			},
		},
		{
			name: "pytorch",
			resolver: PyTorchResolver{
				OS:         "linux",
				Arch:       "amd64",
				Candidates: []string{"python3"},
				Probe: func(context.Context, string) (pyTorchProbe, error) {
					t.Fatal("PyTorch probe should not run for unsupported architecture.moe")
					return pyTorchProbe{}, nil
				},
			},
		},
		{
			name: "torchtitan",
			resolver: TorchTitanResolver{
				OS:         "linux",
				Arch:       "amd64",
				Candidates: []string{"python3"},
				Probe: func(context.Context, string) (torchTitanProbe, error) {
					t.Fatal("TorchTitan probe should not run for unsupported architecture.moe")
					return torchTitanProbe{}, nil
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tc.resolver.Resolve(context.Background(), req)
			if err == nil {
				t.Fatalf("%s resolver accepted architecture.moe; expected W3 rejection", tc.name)
			}
			if !strings.Contains(err.Error(), "architecture.moe") || !strings.Contains(err.Error(), "W3") {
				t.Fatalf("%s resolver error = %q; want architecture.moe W3 message", tc.name, err.Error())
			}
		})
	}
}
