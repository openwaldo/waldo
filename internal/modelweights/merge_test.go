// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package modelweights

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type fixtureTensor struct {
	dtype  string
	shape  []uint64
	values []float32
}

func writeFixture(t *testing.T, tensors map[string]fixtureTensor) string {
	t.Helper()
	header := map[string]any{"__metadata__": map[string]string{"format": "pt"}}
	var payload []byte
	for _, name := range []string{"a.weight", "b.weight"} {
		tensor, ok := tensors[name]
		if !ok {
			continue
		}
		width := uint64(2)
		if tensor.dtype == "F32" {
			width = 4
		}
		raw := make([]byte, uint64(len(tensor.values))*width)
		for index, value := range tensor.values {
			if width == 4 {
				binary.LittleEndian.PutUint32(raw[index*4:], math.Float32bits(value))
			} else {
				binary.LittleEndian.PutUint16(raw[index*2:], bfloat16(value))
			}
		}
		header[name] = Descriptor{tensor.dtype, tensor.shape, []uint64{uint64(len(payload)), uint64(len(payload) + len(raw))}}
		payload = append(payload, raw...)
	}
	encoded, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var length [8]byte
	binary.LittleEndian.PutUint64(length[:], uint64(len(encoded)))
	path := filepath.Join(t.TempDir(), "model.safetensors")
	if err := os.WriteFile(path, append(append(length[:], encoded...), payload...), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func readFixture(t *testing.T, path, name string) []float32 {
	t.Helper()
	source, err := openMergeSource(path)
	if err != nil {
		t.Fatal(err)
	}
	defer source.file.Close()
	descriptor := source.tensors[name]
	width := uint64(2)
	if descriptor.DType == "F32" {
		width = 4
	}
	raw := make([]byte, descriptor.DataOffsets[1]-descriptor.DataOffsets[0])
	if _, err := source.file.ReadAt(raw, source.dataStart+int64(descriptor.DataOffsets[0])); err != nil {
		t.Fatal(err)
	}
	values := make([]float32, uint64(len(raw))/width)
	for index := range values {
		values[index] = decodeFloat(raw, index, width)
	}
	return values
}

func TestMergeAveragesEveryTensor(t *testing.T) {
	first := writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{2}, []float32{1, 2}}, "b.weight": {"F32", []uint64{1}, []float32{0.5}}})
	second := writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{2}, []float32{3, 4}}, "b.weight": {"F32", []uint64{1}, []float32{1.5}}})
	destination := filepath.Join(t.TempDir(), "merged.safetensors")
	descriptors, err := Merge([]string{first, second}, nil, destination)
	if err != nil {
		t.Fatal(err)
	}
	if len(descriptors) != 2 || descriptors["a.weight"].DType != "BF16" || descriptors["b.weight"].DType != "F32" {
		t.Fatalf("descriptors = %+v", descriptors)
	}
	if got := readFixture(t, destination, "a.weight"); got[0] != 2 || got[1] != 3 {
		t.Fatalf("a.weight = %v", got)
	}
	if got := readFixture(t, destination, "b.weight"); got[0] != 1 {
		t.Fatalf("b.weight = %v", got)
	}
}

func TestMergeWeightsSources(t *testing.T) {
	first := writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{1}, []float32{1}}})
	second := writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{1}, []float32{4}}})
	destination := filepath.Join(t.TempDir(), "merged.safetensors")
	if _, err := Merge([]string{first, second}, []float64{1, 3}, destination); err != nil {
		t.Fatal(err)
	}
	if got := readFixture(t, destination, "a.weight"); got[0] != 3.25 {
		t.Fatalf("a.weight = %v", got)
	}
}

// Finite values can still overflow float32 while they are averaged; the
// merge fails rather than write Inf. Subnormal results are what IEEE float32
// computes.
func TestMergeRefusesAnAverageFloat32CannotHold(t *testing.T) {
	merge := func(value float32, weights []float64) (float32, error) {
		first := writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{1}, []float32{value}}})
		second := writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{1}, []float32{0}}})
		destination := filepath.Join(t.TempDir(), "merged.safetensors")
		if _, err := Merge([]string{first, second}, weights, destination); err != nil {
			return 0, err
		}
		return readFixture(t, destination, "a.weight")[0], nil
	}
	if _, err := merge(3e38, []float64{2, 1}); err == nil || !strings.Contains(err.Error(), "overflows") {
		t.Fatalf("overflow error = %v", err)
	}
	if got, err := merge(0x1p-126, []float64{0.5, 0.5}); err != nil || got != 0x1p-127 {
		t.Fatalf("subnormal mean = %v, %v", got, err)
	}
}

func TestBFloat16RoundsToNearestEven(t *testing.T) {
	for value, want := range map[float32]uint16{1: 0x3f80, 1 + 1.0/256: 0x3f80, 1 + 3.0/256: 0x3f82, 1 + 1.5/256: 0x3f81, -2: 0xc000, float32(math.Inf(1)): 0x7f80} {
		if got := bfloat16(value); got != want {
			t.Fatalf("bfloat16(%v) = %#x, want %#x", value, got, want)
		}
	}
	if got := bfloat16(float32(math.NaN())); got != 0x7fc0 {
		t.Fatalf("bfloat16(NaN) = %#x", got)
	}
}

func TestMergeRejectsIncompatibleSources(t *testing.T) {
	base := writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{2}, []float32{1, 2}}})
	for name, test := range map[string]struct {
		other   string
		weights []float64
		want    string
	}{
		"shape":   {writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{1, 2}, []float32{1, 2}}}), nil, "dtype and shape"},
		"dtype":   {writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{2}, []float32{1, 2}}}), nil, "dtype and shape"},
		"tensors": {writeFixture(t, map[string]fixtureTensor{"a.weight": {"BF16", []uint64{2}, []float32{1, 2}}, "b.weight": {"BF16", []uint64{1}, []float32{1}}}), nil, "tensors"},
		"weights": {base, []float64{1, 0}, "positive"},
		// 1e-50 rounds to zero in float32 and 1e300 overflows, so neither is the weight applied.
		"underflow": {base, []float64{1e-50, 1}, "float32"},
		"overflow":  {base, []float64{1e300, 1e300}, "float32"},
		"sum":       {base, []float64{3e38, 3e38}, "sum"},
		// Subnormal weights lose their precision, and large ones overflow the products.
		"subnormal": {base, []float64{1.4e-45, 1.4e-45}, "float32"},
		"products":  {base, []float64{1e38, 1e38}, "overflows"},
	} {
		destination := filepath.Join(t.TempDir(), "merged.safetensors")
		if _, err := Merge([]string{base, test.other}, test.weights, destination); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Fatalf("%s: error = %v", name, err)
		}
		if _, err := os.Stat(destination); !os.IsNotExist(err) {
			t.Fatalf("%s: merge left %s behind", name, destination)
		}
	}
	if _, err := Merge([]string{base}, nil, filepath.Join(t.TempDir(), "merged.safetensors")); err == nil {
		t.Fatal("a single source merged")
	}
}

func TestMergeRejectsPayloadsThatDoNotTile(t *testing.T) {
	good := writeFixture(t, map[string]fixtureTensor{"a.weight": {"F32", []uint64{1}, []float32{1}}, "b.weight": {"F32", []uint64{1}, []float32{2}}})
	write := func(a, b []uint64, payload int) string {
		encoded, err := json.Marshal(map[string]Descriptor{"a.weight": {"F32", []uint64{1}, a}, "b.weight": {"F32", []uint64{1}, b}})
		if err != nil {
			t.Fatal(err)
		}
		var length [8]byte
		binary.LittleEndian.PutUint64(length[:], uint64(len(encoded)))
		path := filepath.Join(t.TempDir(), "model.safetensors")
		if err := os.WriteFile(path, append(append(length[:], encoded...), make([]byte, payload)...), 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	for name, test := range map[string]struct {
		bad  string
		want string
	}{
		"overlap":  {write([]uint64{0, 4}, []uint64{0, 4}, 4), "overlapping"},
		"gap":      {write([]uint64{0, 4}, []uint64{8, 12}, 12), "gap"},
		"trailing": {write([]uint64{0, 4}, []uint64{4, 8}, 12), "unclaimed"},
	} {
		destination := filepath.Join(t.TempDir(), "merged.safetensors")
		if _, err := Merge([]string{test.bad, good}, nil, destination); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Fatalf("%s: error = %v", name, err)
		}
		if _, err := Merge([]string{good, test.bad}, nil, destination); err == nil || !strings.Contains(err.Error(), test.want) {
			t.Fatalf("%s second: error = %v", name, err)
		}
	}
}

// A momentum carried in from a pull or an origin holding NaN or Inf is refused, not stepped from: every closer would
// agree on the NaN weights it makes.
func TestMergeOuterRefusesANonFiniteMomentum(t *testing.T) {
	for _, value := range []float32{float32(math.NaN()), float32(math.Inf(1))} {
		directory := t.TempDir()
		_, err := MergeOuter([]string{writeFixture(t, f32(0.5, 2.5)), writeFixture(t, f32(0, 1.5))}, nil, filepath.Join(directory, "m.safetensors"),
			Outer{Previous: writeFixture(t, f32(1, 2)), Momentum: writeFixture(t, f32(value, 0)), MomentumDestination: filepath.Join(directory, "c.safetensors"), Mu: 0.5, LearningRate: 0.5})
		if err == nil || !strings.Contains(err.Error(), "momentum") {
			t.Errorf("momentum %v: %v", value, err)
		}
	}
}

// A momentum that overflows float32 while the merge stays finite is an overflow too, not an Inf for the next round.
func TestMergeOuterRefusesAMomentumThatOverflows(t *testing.T) {
	directory := t.TempDir()
	_, err := MergeOuter([]string{writeFixture(t, f32(-1e38)), writeFixture(t, f32(-1e38))}, nil, filepath.Join(directory, "m.safetensors"),
		Outer{Previous: writeFixture(t, f32(0)), Momentum: writeFixture(t, f32(3e38)), MomentumDestination: filepath.Join(directory, "c.safetensors"), Mu: 0.9, LearningRate: 0.5})
	if err == nil || !strings.Contains(err.Error(), "overflows") {
		t.Errorf("merged: %v", err)
	}
}

// Where the mean carries a value no step can be taken from, as every source holding a -Inf mask constant, or one
// holding an Inf the plain mean keeps, the outer step writes the mean's value with momentum 0, as the plain mean would,
// and the next round's step takes up from there.
func TestMergeOuterKeepsAValueTheMeanCarries(t *testing.T) {
	inf := float32(math.Inf(1))
	for name, test := range map[string]struct {
		sources  [][]float32
		previous []float32
		want     float32
	}{
		"every source's -Inf": {[][]float32{{-inf, 1}, {-inf, 2}}, []float32{-inf, 1.5}, -inf},
		"one source's +Inf":   {[][]float32{{inf, 1}, {0, 2}}, []float32{0, 1.5}, inf},
		"the base's -Inf":     {[][]float32{{0, 1}, {0, 2}}, []float32{-inf, 1.5}, 0},
	} {
		t.Run(name, func(t *testing.T) {
			var sources []string
			for _, values := range test.sources {
				sources = append(sources, writeFixture(t, f32(values...)))
			}
			merged, momentum := outer(t, sources, writeFixture(t, f32(test.previous...)), "", 0.5, 0.5)
			if got := readFixture(t, merged, "a.weight")[0]; got != test.want {
				t.Fatalf("merged %v, want the mean's %v", got, test.want)
			}
			if got := readFixture(t, momentum, "a.weight")[0]; got != 0 {
				t.Fatalf("momentum %v, want 0", got)
			}
			next := Outer{Previous: merged, Momentum: momentum, MomentumDestination: filepath.Join(t.TempDir(), "next.safetensors"), Mu: 0.5, LearningRate: 0.5}
			if _, err := MergeOuter(sources, nil, filepath.Join(t.TempDir(), "next-merge.safetensors"), next); err != nil {
				t.Fatalf("the next round: %v", err)
			}
		})
	}
}

// A NaN the merge writes is one NaN, 0x7fc00000, whatever bits the sources or the CPU's arithmetic gave it: closers
// on amd64 and arm64 write the same bytes.
func TestMergeWritesOneNaN(t *testing.T) {
	odd := math.Float32frombits(0xffc00001) // a NaN with its sign set and a payload
	sources := []string{writeFixture(t, f32(odd, 1)), writeFixture(t, f32(odd, 2))}
	destination := filepath.Join(t.TempDir(), "merged.safetensors")
	if _, err := Merge(sources, nil, destination); err != nil {
		t.Fatal(err)
	}
	merged, _ := outer(t, sources, writeFixture(t, f32(0, 1.5)), "", 0.5, 0.5)
	for _, path := range []string{destination, merged} {
		if got := math.Float32bits(readFixture(t, path, "a.weight")[0]); got != 0x7fc00000 {
			t.Errorf("%s: NaN written as %#x", filepath.Base(path), got)
		}
	}
}
