// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package modelweights

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func f32(values ...float32) map[string]fixtureTensor {
	return map[string]fixtureTensor{"a.weight": {"F32", []uint64{uint64(len(values))}, values}}
}

func outer(t *testing.T, sources []string, previous, momentum string, mu, learningRate float64) (string, string) {
	t.Helper()
	directory := t.TempDir()
	merged, carried := filepath.Join(directory, "model.safetensors"), filepath.Join(directory, "momentum.safetensors")
	if _, err := MergeOuter(sources, nil, merged, Outer{Previous: previous, Momentum: momentum, MomentumDestination: carried, Mu: mu, LearningRate: learningRate}); err != nil {
		t.Fatal(err)
	}
	return merged, carried
}

// Two rounds worked by hand, mu 0.5 and lr 0.5, every value exact in binary:
//
//	round 1: previous [1, 2], mean of [0.5, 2.5] and [0, 1.5] is [0.25, 2]; delta [0.75, 0]; m from 0 is [0.75, 0];
//	         merge = previous - 0.5 * (0.5*m + delta) = [1 - 0.5625, 2] = [0.4375, 2]
//	round 2: previous [0.4375, 2], mean of [0.25, 3] and [0.125, 2] is [0.1875, 2.5]; delta [0.25, -0.5];
//	         m = 0.5*[0.75, 0] + delta = [0.625, -0.5]; merge = [0.4375 - 0.28125, 2 + 0.375] = [0.15625, 2.375]
func TestMergeOuterTakesDiLoCosNesterovStepOverTwoRounds(t *testing.T) {
	merged, momentum := outer(t, []string{writeFixture(t, f32(0.5, 2.5)), writeFixture(t, f32(0, 1.5))}, writeFixture(t, f32(1, 2)), "", 0.5, 0.5)
	if got := readFixture(t, merged, "a.weight"); !reflect.DeepEqual(got, []float32{0.4375, 2}) {
		t.Fatalf("round 1 merge = %v", got)
	}
	if got := readFixture(t, momentum, "a.weight"); !reflect.DeepEqual(got, []float32{0.75, 0}) {
		t.Fatalf("round 1 momentum = %v", got)
	}
	merged, momentum = outer(t, []string{writeFixture(t, f32(0.25, 3)), writeFixture(t, f32(0.125, 2))}, merged, momentum, 0.5, 0.5)
	if got := readFixture(t, merged, "a.weight"); !reflect.DeepEqual(got, []float32{0.15625, 2.375}) {
		t.Fatalf("round 2 merge = %v", got)
	}
	if got := readFixture(t, momentum, "a.weight"); !reflect.DeepEqual(got, []float32{0.625, -0.5}) {
		t.Fatalf("round 2 momentum = %v", got)
	}
}

// With mu 0 and lr 1 the outer step is previous - (previous - mean): the plain mean's bytes, tensor for tensor.
func TestMergeOuterWithNoMomentumAndAFullStepIsThePlainMean(t *testing.T) {
	tensors := func(offset float32) map[string]fixtureTensor {
		return map[string]fixtureTensor{"a.weight": {"BF16", []uint64{3}, []float32{0.3 + offset, -1.7 * offset, 12.5 - offset}},
			"b.weight": {"F32", []uint64{2}, []float32{0.1 * offset, 3.3 + offset}}}
	}
	sources := []string{writeFixture(t, tensors(0.11)), writeFixture(t, tensors(0.37)), writeFixture(t, tensors(-0.23))}
	weights := []float64{1, 2, 3}
	plain := filepath.Join(t.TempDir(), "plain.safetensors")
	if _, err := Merge(sources, weights, plain); err != nil {
		t.Fatal(err)
	}
	directory := t.TempDir()
	stepped := filepath.Join(directory, "model.safetensors")
	if _, err := MergeOuter(sources, weights, stepped, Outer{Previous: writeFixture(t, tensors(0.71)), MomentumDestination: filepath.Join(directory, "momentum.safetensors"),
		Mu: 0, LearningRate: 1}); err != nil {
		t.Fatal(err)
	}
	want, _ := os.ReadFile(plain)
	got, _ := os.ReadFile(stepped)
	if !bytes.Equal(got, want) {
		t.Fatal("mu 0 and lr 1 don't give the plain mean's bytes")
	}
}

// The step reads the mean before it's rounded to bfloat16: the mean of 1 and 1+2^-7 is 1+2^-8, which bf16 rounds to 1, a
// delta of 0. Unrounded, delta is -2^-8, and with mu 0.5 and lr 1 the merge is 1 + 1.5*2^-8, which bf16 rounds up a step.
func TestMergeOuterStepsFromTheFloat32Mean(t *testing.T) {
	bf16 := func(value float32) map[string]fixtureTensor {
		return map[string]fixtureTensor{"a.weight": {"BF16", []uint64{1}, []float32{value}}}
	}
	merged, momentum := outer(t, []string{writeFixture(t, bf16(1)), writeFixture(t, bf16(1+0x1p-7))}, writeFixture(t, bf16(1)), "", 0.5, 1)
	if got := readFixture(t, merged, "a.weight"); got[0] != 1+0x1p-7 {
		t.Fatalf("merge = %v, want %v", got, 1+0x1p-7)
	}
	if got := readFixture(t, momentum, "a.weight"); got[0] != -0x1p-8 {
		t.Fatalf("momentum = %v, want %v", got, -0x1p-8)
	}
}

func TestMergeOuterWritesTheSameBytesTwice(t *testing.T) {
	sources := []string{writeFixture(t, f32(0.3, -1.1, 7)), writeFixture(t, f32(0.7, 2.9, -4))}
	previous, momentum := writeFixture(t, f32(0.5, 0.5, 0.5)), writeFixture(t, f32(0.01, -0.02, 0.03))
	firstMerge, firstMomentum := outer(t, sources, previous, momentum, 0.9, 0.7)
	secondMerge, secondMomentum := outer(t, sources, previous, momentum, 0.9, 0.7)
	for _, pair := range [][2]string{{firstMerge, secondMerge}, {firstMomentum, secondMomentum}} {
		one, _ := os.ReadFile(pair[0])
		two, _ := os.ReadFile(pair[1])
		if !bytes.Equal(one, two) {
			t.Fatalf("%s and %s differ", pair[0], pair[1])
		}
	}
}

func TestMergeOuterRefusesWhatItCannotStepFrom(t *testing.T) {
	sources := []string{writeFixture(t, f32(1, 2)), writeFixture(t, f32(3, 4))}
	previous := writeFixture(t, f32(1, 1))
	for _, test := range []struct {
		name  string
		outer Outer
		want  string
	}{
		{"momentum of 1", Outer{Previous: previous, Mu: 1, LearningRate: 0.7}, "momentum"},
		{"no learning rate", Outer{Previous: previous, Mu: 0.9}, "learning rate"},
		{"no previous", Outer{Mu: 0.9, LearningRate: 0.7}, "previous"},
		{"a previous of another shape", Outer{Previous: writeFixture(t, f32(1, 1, 1)), Mu: 0.9, LearningRate: 0.7}, "does not match"},
		{"a momentum of another shape", Outer{Previous: previous, Momentum: writeFixture(t, f32(0)), Mu: 0.9, LearningRate: 0.7}, "does not match"},
		{"a momentum in bf16", Outer{Previous: previous, Momentum: writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{2}, []float32{0, 0}}}),
			Mu: 0.9, LearningRate: 0.7}, "does not match"},
	} {
		t.Run(test.name, func(t *testing.T) {
			directory := t.TempDir()
			test.outer.MomentumDestination = filepath.Join(directory, "momentum.safetensors")
			_, err := MergeOuter(sources, nil, filepath.Join(directory, "model.safetensors"), test.outer)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("err = %v, want %q", err, test.want)
			}
			if entries, _ := os.ReadDir(directory); len(entries) != 0 {
				t.Fatalf("left %v behind", entries)
			}
		})
	}
}
