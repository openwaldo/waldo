// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package modelweights

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"reflect"
	"sort"
)

type mergeSource struct {
	file      *os.File
	tensors   map[string]Descriptor
	dataStart int64
}

// ValidateWeights refuses weights that float32 would change, so recorded and applied weights match.
func ValidateWeights(weights []float64) (float64, error) {
	var total float64
	for _, weight := range weights {
		if applied := float32(weight); !(applied >= 0x1p-126) || math.IsInf(float64(applied), 0) {
			return 0, fmt.Errorf("merge weights must be positive, normal, and finite in float32; got %g", weight)
		}
		total += weight
	}
	if math.IsInf(float64(float32(total)), 0) {
		return 0, fmt.Errorf("merge weights must sum to a finite float32; got %g", total)
	}
	return total, nil
}

// Outer is DiLoCo's outer step on a merge (Douillard et al., 2023), with Nesterov momentum: the round's mean is a step
// from Previous, the base its units trained from, and Momentum is the float32 momentum Previous's merge carried, or
// "" for none (a segment's first merge). The new momentum goes to MomentumDestination.
type Outer struct {
	Previous, Momentum, MomentumDestination string
	Mu, LearningRate                        float64
}

// Merge accumulates in float32 in source order, so the same inputs always produce the same bytes.
func Merge(sources []string, weights []float64, destination string) (map[string]Descriptor, error) {
	return merge(sources, weights, destination, nil)
}

// ValidOuterStep is an outer step's range: a momentum from 0 to below 1, and a learning rate above 0 to 2.
func ValidOuterStep(mu, learningRate float64) bool {
	return mu >= 0 && mu < 1 && learningRate > 0 && learningRate <= 2
}

// MergeOuter takes Merge's float32 mean, before it's rounded to the parameter dtype, and steps from the base by it:
//
//	delta = previous - mean
//	m     = mu * m + delta
//	merge = previous - lr * (mu * m + delta)
//
// in float64, each multiply rounded by an explicit conversion so no compiler fuses it into an add, and every machine
// writes the same bytes. The merge is rounded to the parameter dtype as Merge's is, and m to float32. With mu 0 and
// lr 1 it is previous - (previous - mean), which float64 holds exactly for float32 values within 2^29 of each other:
// Merge's bytes. Where a source or previous holds NaN or Inf, there is no step: the merge is Merge's value, and m 0.
func MergeOuter(sources []string, weights []float64, destination string, outer Outer) (map[string]Descriptor, error) {
	if !ValidOuterStep(outer.Mu, outer.LearningRate) {
		return nil, fmt.Errorf("an outer step needs a momentum from 0 to below 1 and a learning rate above 0 to 2; got %g and %g", outer.Mu, outer.LearningRate)
	}
	if outer.Previous == "" || outer.MomentumDestination == "" {
		return nil, fmt.Errorf("an outer step needs the previous weights and a momentum destination")
	}
	return merge(sources, weights, destination, &outer)
}

func merge(sources []string, weights []float64, destination string, outer *Outer) (map[string]Descriptor, error) {
	if len(sources) < 2 {
		return nil, fmt.Errorf("a merge needs at least two sources")
	}
	if weights == nil {
		weights = make([]float64, len(sources))
		for index := range weights {
			weights[index] = 1
		}
	}
	if len(weights) != len(sources) {
		return nil, fmt.Errorf("a merge needs one weight per source; got %d for %d sources", len(weights), len(sources))
	}
	total, err := ValidateWeights(weights)
	if err != nil {
		return nil, err
	}
	opened := make([]mergeSource, 0, len(sources))
	defer func() {
		for _, source := range opened {
			_ = source.file.Close()
		}
	}()
	for _, path := range sources {
		source, err := openMergeSource(path)
		if err != nil {
			return nil, err
		}
		opened = append(opened, source)
	}
	names := make([]string, 0, len(opened[0].tensors))
	for name, descriptor := range opened[0].tensors {
		if descriptor.DType != "BF16" && descriptor.DType != "F32" {
			return nil, fmt.Errorf("tensor %s is %s; merges support BF16 and F32", name, descriptor.DType)
		}
		names = append(names, name)
	}
	sort.Strings(names)
	// matches checks a file has the first source's tensors and shapes, in its dtypes or the one given.
	matches := func(path string, source mergeSource, dtype string) error {
		if len(source.tensors) != len(names) {
			return fmt.Errorf("%s has %d tensors; %s has %d", path, len(source.tensors), sources[0], len(names))
		}
		for _, name := range names {
			want, got := opened[0].tensors[name], source.tensors[name]
			if got.DType != want.DType && dtype == "" || dtype != "" && got.DType != dtype || !reflect.DeepEqual(got.Shape, want.Shape) {
				return fmt.Errorf("%s tensor %s does not match %s in dtype and shape", path, name, sources[0])
			}
		}
		return nil
	}
	for index, source := range opened[1:] {
		if err := matches(sources[index+1], source, ""); err != nil {
			return nil, err
		}
	}
	// The outer step's previous weights, and its momentum (F32) if it has one; closed with the sources, never averaged.
	var stepped []mergeSource
	defer func() {
		for _, source := range stepped {
			_ = source.file.Close()
		}
	}()
	if outer != nil {
		for _, part := range [][2]string{{outer.Previous, ""}, {outer.Momentum, "F32"}} {
			if part[0] == "" {
				continue
			}
			source, err := openMergeSource(part[0])
			if err != nil {
				return nil, err
			}
			stepped = append(stepped, source)
			if err := matches(part[0], source, part[1]); err != nil {
				return nil, err
			}
		}
	}
	output, result, err := create(destination, names, opened[0].tensors, "")
	if err != nil {
		return nil, err
	}
	var carry *os.File
	if outer != nil {
		if carry, _, err = create(outer.MomentumDestination, names, opened[0].tensors, "F32"); err != nil {
			_ = output.Close()
			_ = os.Remove(destination)
			return nil, err
		}
	}
	committed := false
	defer func() {
		for path, file := range map[string]*os.File{destination: output, outer.momentumPath(): carry} {
			if file == nil {
				continue
			}
			_ = file.Close()
			if !committed {
				_ = os.Remove(path)
			}
		}
	}()
	// Python and MLX evaluate the same mean as float32(sum of weights) in float64.
	divisor := float32(total)
	for _, name := range names {
		descriptor := opened[0].tensors[name]
		width := uint64(2)
		if descriptor.DType == "F32" {
			width = 4
		}
		size := descriptor.DataOffsets[1] - descriptor.DataOffsets[0]
		sums := make([]float32, size/width)
		// carried marks values a source already held as Inf or NaN.
		carried := make([]bool, len(sums))
		raw := make([]byte, size)
		for index, source := range opened {
			start := source.tensors[name].DataOffsets[0]
			if _, err := source.file.ReadAt(raw, source.dataStart+int64(start)); err != nil {
				return nil, fmt.Errorf("read %s tensor %s: %w", sources[index], name, err)
			}
			share := float32(weights[index])
			for element := range sums {
				value := decodeFloat(raw, element, width)
				carried[element] = carried[element] || !finite(value)
				// The explicit conversion stops Go from fusing the multiply into the add.
				sums[element] += float32(value * share)
			}
		}
		var base, momentum, carried32 []byte
		if outer != nil {
			base, momentum, carried32 = make([]byte, size), make([]byte, len(sums)*4), make([]byte, len(sums)*4)
			for index, source := range stepped { // Previous, then the momentum if there is one; none is zeros
				if _, err := source.file.ReadAt([][]byte{base, momentum}[index], source.dataStart+int64(source.tensors[name].DataOffsets[0])); err != nil {
					return nil, fmt.Errorf("read the outer step's tensor %s: %w", name, err)
				}
			}
		}
		for element, sum := range sums {
			mean := sum / divisor
			if !finite(mean) && !carried[element] {
				return nil, fmt.Errorf("averaging overflows float32 in tensor %s", name)
			}
			if outer != nil {
				previous, before := float64(decodeFloat(base, element, width)), float64(decodeFloat(momentum, element, 4))
				if !finite(float32(before)) {
					return nil, fmt.Errorf("the outer step's momentum holds NaN or Inf in tensor %s", name)
				}
				// No step from a value that isn't a number: the mean's, as Merge writes it, and momentum 0.
				if !carried[element] && finite(float32(previous)) {
					delta := previous - float64(mean)
					after := float64(outer.Mu*before) + delta
					next := previous - float64(outer.LearningRate*(float64(outer.Mu*after)+delta))
					if !finite(float32(next)) || !finite(float32(after)) {
						return nil, fmt.Errorf("the outer step overflows float32 in tensor %s", name)
					}
					mean = float32(next)
					encodeFloat(carried32, element, 4, float32(after))
				}
			}
			encodeFloat(raw, element, width, mean)
		}
		if _, err := output.Write(raw); err != nil {
			return nil, fmt.Errorf("write tensor %s: %w", name, err)
		}
		if carry != nil {
			if _, err := carry.Write(carried32); err != nil {
				return nil, fmt.Errorf("write momentum %s: %w", name, err)
			}
		}
	}
	for _, file := range []*os.File{output, carry} {
		if file == nil {
			continue
		}
		if err := file.Sync(); err != nil {
			return nil, err
		}
		if err := file.Close(); err != nil {
			return nil, err
		}
	}
	committed = true
	return result, nil
}

func (outer *Outer) momentumPath() string {
	if outer == nil {
		return ""
	}
	return outer.MomentumDestination
}

// create starts a safetensors file at path, new, with the named tensors in order, each in its own dtype or the one given.
func create(path string, names []string, tensors map[string]Descriptor, dtype string) (*os.File, map[string]Descriptor, error) {
	result := make(map[string]Descriptor, len(names))
	header := map[string]any{"__metadata__": map[string]string{"format": "pt", "merged_by": "openwaldo"}}
	var offset uint64
	for _, name := range names {
		descriptor := tensors[name]
		length := descriptor.DataOffsets[1] - descriptor.DataOffsets[0]
		if dtype != "" && dtype != descriptor.DType {
			descriptor.DType, length = dtype, length/2*4 // BF16 to F32
		}
		result[name] = Descriptor{descriptor.DType, descriptor.Shape, []uint64{offset, offset + length}}
		header[name] = result[name]
		offset += length
	}
	encoded, err := json.Marshal(header)
	if err != nil {
		return nil, nil, err
	}
	for len(encoded)%8 != 0 {
		encoded = append(encoded, ' ')
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
	if err != nil {
		return nil, nil, err
	}
	var length [8]byte
	binary.LittleEndian.PutUint64(length[:], uint64(len(encoded)))
	if _, err = file.Write(length[:]); err == nil {
		_, err = file.Write(encoded)
	}
	if err != nil {
		_ = file.Close()
		_ = os.Remove(path)
		return nil, nil, err
	}
	return file, result, nil
}

func openMergeSource(path string) (mergeSource, error) {
	file, err := os.Open(path)
	if err != nil {
		return mergeSource{}, err
	}
	header, dataStart, err := readHeader(file)
	if err != nil {
		_ = file.Close()
		return mergeSource{}, fmt.Errorf("%s: %w", path, err)
	}
	info, err := file.Stat()
	if err != nil {
		_ = file.Close()
		return mergeSource{}, err
	}
	dataBytes := uint64(info.Size() - dataStart)
	tensors := make(map[string]Descriptor, len(header))
	var ranges [][2]uint64
	for name, raw := range header {
		if name == "__metadata__" {
			continue
		}
		var descriptor Descriptor
		if err := json.Unmarshal(raw, &descriptor); err != nil {
			_ = file.Close()
			return mergeSource{}, fmt.Errorf("%s tensor %s: %w", path, name, err)
		}
		expected, err := tensorBytes(descriptor)
		if err != nil || len(descriptor.DataOffsets) != 2 || descriptor.DataOffsets[1] > dataBytes || descriptor.DataOffsets[1] < descriptor.DataOffsets[0] || descriptor.DataOffsets[1]-descriptor.DataOffsets[0] != expected {
			_ = file.Close()
			return mergeSource{}, fmt.Errorf("%s tensor %s has an invalid payload", path, name)
		}
		ranges = append(ranges, [2]uint64{descriptor.DataOffsets[0], descriptor.DataOffsets[1]})
		tensors[name] = descriptor
	}
	if err := checkPayloadRanges(path, ranges, dataBytes); err != nil {
		_ = file.Close()
		return mergeSource{}, err
	}
	return mergeSource{file, tensors, dataStart}, nil
}

func finite(value float32) bool {
	return value == value && !math.IsInf(float64(value), 0)
}

func decodeFloat(raw []byte, index int, width uint64) float32 {
	if width == 4 {
		return math.Float32frombits(binary.LittleEndian.Uint32(raw[index*4:]))
	}
	return math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[index*2:])) << 16)
}

func encodeFloat(raw []byte, index int, width uint64, value float32) {
	if width == 4 {
		bits := math.Float32bits(value)
		if value != value {
			bits = 0x7fc00000 // one NaN, whatever bits the sources or the CPU gave it, as bfloat16 writes one
		}
		binary.LittleEndian.PutUint32(raw[index*4:], bits)
		return
	}
	binary.LittleEndian.PutUint16(raw[index*2:], bfloat16(value))
}

// bfloat16 rounds to nearest, ties to even, as MLX and PyTorch do.
func bfloat16(value float32) uint16 {
	if value != value {
		return 0x7fc0
	}
	bits := math.Float32bits(value)
	return uint16((bits + 0x7fff + (bits>>16)&1) >> 16)
}
