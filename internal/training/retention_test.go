// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import "testing"

func TestResolveParametersValidatesKeepLastCheckpoints(t *testing.T) {
	base := Parameters{Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42}
	resolved, err := ResolveParameters(base)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.KeepLastCheckpoints != 0 {
		t.Fatalf("default KeepLastCheckpoints = %d, want 0", resolved.KeepLastCheckpoints)
	}

	three := 3
	base.KeepLastCheckpoints = &three
	resolved, err = ResolveParameters(base)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.KeepLastCheckpoints != 3 {
		t.Fatalf("KeepLastCheckpoints = %d, want 3", resolved.KeepLastCheckpoints)
	}

	for _, invalid := range []int{-1, 100_001} {
		v := invalid
		bad := base
		bad.KeepLastCheckpoints = &v
		if _, err := ResolveParameters(bad); err == nil {
			t.Fatalf("invalid keep_last_checkpoints=%d was accepted", invalid)
		}
	}
}
