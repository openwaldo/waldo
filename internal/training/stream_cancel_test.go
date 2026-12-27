// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"context"
	"errors"
	"path/filepath"
	"testing"
)

func cancellationTestParameters(t *testing.T, profile string) ResolvedParameters {
	t.Helper()
	request := Parameters{Profile: profile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42}
	if profile == WeightedProfile {
		request.CorpusWeights = map[string]uint64{"corpus-a": 1, "corpus-b": 1}
	}
	parameters, err := ResolveParameters(request)
	if err != nil {
		t.Fatal(err)
	}
	return parameters
}

func TestCanceledCanonicalStreamStopsBeforeOpeningShards(t *testing.T) {
	missing := func(name, corpusName string) Input {
		return Input{Path: filepath.Join(t.TempDir(), name+".parquet"), SHA256: name, Corpus: corpusName}
	}
	for _, profile := range []string{ShuffledProfile, BalancedProfile, WeightedProfile} {
		t.Run(profile, func(t *testing.T) {
			source, err := NewCanonicalRecordSource([]Input{missing("a", "corpus-a"), missing("b", "corpus-b")}, cancellationTestParameters(t, profile))
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			err = source.Stream(ctx, func(Record) error {
				t.Fatal("a canceled stream delivered a record")
				return nil
			})
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("Stream() error = %v, want context.Canceled", err)
			}
		})
	}
}

func TestBalancedStreamReportsCancellationDuringConsumption(t *testing.T) {
	for _, profile := range []string{BalancedProfile, WeightedProfile} {
		t.Run(profile, func(t *testing.T) {
			first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4"})
			first.Corpus = "corpus-a"
			second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4"})
			second.Corpus = "corpus-b"
			source, err := NewCanonicalRecordSource([]Input{first, second}, cancellationTestParameters(t, profile))
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			delivered := 0
			err = source.Stream(ctx, func(Record) error {
				delivered++
				cancel()
				return nil
			})
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("Stream() error = %v, want context.Canceled", err)
			}
			if delivered != 1 {
				t.Fatalf("delivered %d records, want only the one consumed before cancellation", delivered)
			}
		})
	}
}
