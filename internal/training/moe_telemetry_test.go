// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"math"
	"strings"
	"testing"
)

func TestEventValidatesRoutingTelemetry(t *testing.T) {
	ptr := func(v float64) *float64 { return &v }

	valid := Event{
		Kind:   "progress",
		Step:   10,
		Tokens: 5120,
		Routing: &RoutingTelemetry{
			ExpertUtilization:     ptr(1.0),
			RouterEntropy:         ptr(0.94),
			MinLayerRouterEntropy: ptr(0.88),
			LoadBalanceCV:         ptr(0.18),
			RouterAuxLoss:         ptr(0.002),
			DroppedTokenFraction:  ptr(0.0),
		},
	}
	if err := valid.Validate(); err != nil {
		t.Fatalf("valid routing event failed: %v", err)
	}

	invalidCases := []struct {
		name   string
		r      RoutingTelemetry
		substr string
	}{
		{"util-gt-1", RoutingTelemetry{ExpertUtilization: ptr(1.1)}, "expert_utilization"},
		{"entropy-neg", RoutingTelemetry{RouterEntropy: ptr(-0.01)}, "router_entropy"},
		{"min-exceeds-mean", RoutingTelemetry{RouterEntropy: ptr(0.75), MinLayerRouterEntropy: ptr(0.90)}, "min_layer_router_entropy"},
		{"cv-neg", RoutingTelemetry{LoadBalanceCV: ptr(-1.0)}, "load_balance_cv"},
		{"aux-nan", RoutingTelemetry{RouterAuxLoss: ptr(math.NaN())}, "router_aux_loss"},
		{"drop-gt-1", RoutingTelemetry{DroppedTokenFraction: ptr(1.5)}, "dropped_token_fraction"},
	}

	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			ev := Event{Kind: "progress", Step: 1, Tokens: 64, Routing: &tc.r}
			if err := ev.Validate(); err == nil || !strings.Contains(err.Error(), tc.substr) {
				t.Fatalf("error = %v, want substring %q", err, tc.substr)
			}
		})
	}
}
