// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/modelweights"
)

func outerOf(previous string, mu, lr float64, carry bool, parents ...string) Compose {
	compose := mergeOf(parents...)
	compose.Base.Outer = &ComposeOuter{Method: OuterMethodDiLoCo, Momentum: mu, LearningRate: lr, Previous: previous, CarryMomentum: carry}
	return compose
}

func weightsOf(t *testing.T, inspection Inspection) string {
	t.Helper()
	weights, ok := originWeights(inspection.Origin.Artifacts)
	if !ok {
		t.Fatalf("%s has no origin weights", inspection.Model.Name)
	}
	return weights
}

func momentumOf(t *testing.T, inspection Inspection) string {
	t.Helper()
	for _, artifact := range inspection.Origin.Artifacts {
		if artifact.Role == "outer-momentum" && artifact.Path == "origin/artifacts/momentum.safetensors" {
			return artifact.SHA256
		}
	}
	t.Fatalf("%s's origin has no outer momentum: %+v", inspection.Model.Name, inspection.Origin.Artifacts)
	return ""
}

// The outer step is a merge of its own: recorded with the step and the weights it stepped from, its momentum in the
// origin, and at momentum 0 and learning rate 1 it holds the plain mean's weights.
func TestOuterMergeRecordsTheStepAndKeepsItsMomentum(t *testing.T) {
	root := t.TempDir()
	builder := family(t, root)
	base, err := Inspect(root, "base")
	if err != nil {
		t.Fatal(err)
	}
	plain, err := builder.Compose(t.Context(), "plain", mergeOf("left", "right"), nil)
	if err != nil {
		t.Fatal(err)
	}
	same, err := builder.Compose(t.Context(), "same", outerOf("base", 0, 1, false, "left", "right"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if weightsOf(t, same) != weightsOf(t, plain) || same.Origin.Source.Revision == plain.Origin.Source.Revision {
		t.Fatalf("mu 0, lr 1: weights %s against the mean's %s, merge %s against %s", short(weightsOf(t, same)), short(weightsOf(t, plain)), short(same.Origin.Source.Revision), short(plain.Origin.Source.Revision))
	}
	momentumOf(t, same)
	record, err := ReadMerge(same)
	if err != nil {
		t.Fatal(err)
	}
	want := MergeOuter{Method: OuterMethodDiLoCo, Momentum: 0, LearningRate: 1, Previous: MergeOuterPrevious{WeightsSHA256: weightsOf(t, base)}}
	if record.Method != "mean-f32-v1" || record.Schema != 2 || record.Outer == nil || *record.Outer != want {
		t.Fatalf("record = %+v, outer %+v", record, record.Outer)
	}
	// A plain merge's record is schema 1, as before the outer step.
	if plainRecord, err := ReadMerge(plain); err != nil || plainRecord.Schema != 1 || plainRecord.Outer != nil {
		t.Fatalf("plain record = %+v, %v", plainRecord, err)
	}
	stepped, err := builder.Compose(t.Context(), "stepped", outerOf("base", 0.5, 0.5, false, "left", "right"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if weightsOf(t, stepped) == weightsOf(t, plain) {
		t.Fatal("mu 0.5, lr 0.5 gave the plain mean's weights")
	}
	// The same parents, base and step give the same merge, computed again.
	key, weights := stepped.Origin.Source.Revision, weightsOf(t, stepped)
	if err := os.RemoveAll(filepath.Join(root, ".merges")); err != nil {
		t.Fatal(err)
	}
	again, err := builder.Compose(t.Context(), "again", outerOf("base", 0.5, 0.5, false, "right", "left"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if again.Origin.Source.Revision != key || weightsOf(t, again) != weights || momentumOf(t, again) != momentumOf(t, stepped) {
		t.Fatal("the same outer step differs computed again")
	}
}

// A round's merge carries the momentum of the merge its units trained from, when the compose says to.
func TestOuterMergeCarriesThePreviousMomentum(t *testing.T) {
	root := t.TempDir()
	builder := family(t, root)
	stepped, err := builder.Compose(t.Context(), "stepped", outerOf("base", 0.5, 0.5, false, "left", "right"), nil)
	if err != nil {
		t.Fatal(err)
	}
	tune(t, builder, ComposeBase{Model: "stepped"}, "left-2", "left-2")
	tune(t, builder, ComposeBase{Model: "stepped"}, "right-2", "right-2")
	carried, err := builder.Compose(t.Context(), "carried", outerOf("stepped", 0.5, 0.5, true, "left-2", "right-2"), nil)
	if err != nil {
		t.Fatal(err)
	}
	record, err := ReadMerge(carried)
	if err != nil {
		t.Fatal(err)
	}
	if record.Outer == nil || record.Outer.Previous != (MergeOuterPrevious{WeightsSHA256: weightsOf(t, stepped), MomentumSHA256: momentumOf(t, stepped)}) {
		t.Fatalf("outer = %+v", record.Outer)
	}
	fresh, err := builder.Compose(t.Context(), "fresh", outerOf("stepped", 0.5, 0.5, false, "left-2", "right-2"), nil)
	if err != nil {
		t.Fatal(err)
	}
	// The fixture's second round moves its weights far more than its first, so in bfloat16 the carried momentum can
	// round away from the weights; in the float32 momentum it can't.
	if momentumOf(t, fresh) == momentumOf(t, carried) {
		t.Fatal("the carried momentum made no difference")
	}
	if _, err := builder.Compose(t.Context(), "none", outerOf("base", 0.5, 0.5, true, "left", "right"), nil); err == nil || !strings.Contains(err.Error(), "no outer momentum") {
		t.Fatalf("carrying from a model with no momentum: %v", err)
	}
}

// The outer step's update is previous - mean, so the parents must have trained from previous.
func TestOuterMergeRefusesAPreviousTheParentsDidNotTrainFrom(t *testing.T) {
	root := t.TempDir()
	builder := family(t, root)
	pullPlain(t, root, "stranger", mergeableFixture(t, lineageArchitecture(), 2))
	tune(t, builder, ComposeBase{Model: "base"}, "sibling", "sibling")
	for _, previous := range []string{"stranger", "sibling"} {
		if _, err := builder.Compose(t.Context(), "stepped-"+previous, outerOf(previous, 0.9, 0.7, false, "left", "right"), nil); err == nil || !strings.Contains(err.Error(), "didn't train from") {
			t.Fatalf("previous %s: %v", previous, err)
		}
		if _, err := os.Stat(filepath.Join(root, "stepped-"+previous)); !os.IsNotExist(err) {
			t.Fatalf("previous %s left a model: %v", previous, err)
		}
	}
	if _, err := builder.Compose(t.Context(), "stepped", outerOf("missing", 0.9, 0.7, false, "left", "right"), nil); err == nil {
		t.Fatal("a missing previous merged")
	}
	// Nor a merge further back: two rounds' updates aren't one step.
	if _, err := builder.Compose(t.Context(), "stepped", outerOf("base", 0.9, 0.7, false, "left", "right"), nil); err != nil {
		t.Fatal(err)
	}
	tune(t, builder, ComposeBase{Model: "stepped"}, "left-2", "left-2")
	tune(t, builder, ComposeBase{Model: "stepped"}, "right-2", "right-2")
	if _, err := builder.Compose(t.Context(), "two-back", outerOf("base", 0.9, 0.7, false, "left-2", "right-2"), nil); err == nil || !strings.Contains(err.Error(), "merge since") {
		t.Fatalf("previous two rounds back: %v", err)
	}
}

// A model built by one outer step isn't rebuilt by another under its name.
func TestOuterMergeKeepsItsRecordedStep(t *testing.T) {
	root := t.TempDir()
	builder := family(t, root)
	pullPlain(t, root, "stranger", mergeableFixture(t, lineageArchitecture(), 2))
	if _, err := builder.Compose(t.Context(), "stepped", outerOf("base", 0.9, 0.7, false, "left", "right"), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := builder.Compose(t.Context(), "stepped", outerOf("base", 0.9, 0.7, false, "left", "right"), nil); err != nil {
		t.Fatal(err)
	}
	assertMerges(t, root, 1)
	for name, compose := range map[string]Compose{
		"another lr":  outerOf("base", 0.9, 0.5, false, "left", "right"),
		"another mu":  outerOf("base", 0.5, 0.7, false, "left", "right"),
		"plain mean":  mergeOf("left", "right"),
		"another one": outerOf("stranger", 0.9, 0.7, false, "left", "right"),
		"carried":     outerOf("base", 0.9, 0.7, true, "left", "right"),
	} {
		if _, err := builder.ResolveCompose(t.Context(), "stepped", compose, true); err == nil || !strings.Contains(err.Error(), "does not match") {
			t.Fatalf("%s: %v", name, err)
		}
	}
	plain, err := builder.Compose(t.Context(), "plain", mergeOf("left", "right"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := builder.ResolveCompose(t.Context(), "plain", outerOf("base", 0.9, 0.7, false, "left", "right"), true); err == nil || !strings.Contains(err.Error(), "does not match") {
		t.Fatalf("an outer step over a plain merge's name: %v, %s", err, plain.Model.Name)
	}
}

// momentumFor writes a momentum of zeros for a model's weights, a tensor in dtype for each but the first drop.
func momentumFor(t *testing.T, inspection Inspection, dtype string, drop int) []byte {
	t.Helper()
	descriptors, _, err := modelweights.Inspect(filepath.Join(inspection.Path, "origin", "artifacts", "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	width := map[string]uint64{"F32": 4, "BF16": 2}[dtype]
	header, offset := map[string]modelweights.Descriptor{}, uint64(0)
	for _, name := range slices.Sorted(maps.Keys(descriptors))[drop:] {
		size := width
		for _, extent := range descriptors[name].Shape {
			size *= extent
		}
		header[name] = modelweights.Descriptor{DType: dtype, Shape: descriptors[name].Shape, DataOffsets: []uint64{offset, offset + size}}
		offset += size
	}
	encoded, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	for len(encoded)%8 != 0 {
		encoded = append(encoded, ' ')
	}
	return append(append(binary.LittleEndian.AppendUint64(nil, uint64(len(encoded))), encoded...), make([]byte, offset)...)
}

// A package's momentum comes in as its origin's, so a step from the package carries it; one that doesn't fit the
// package's weights is refused where it enters.
func TestPullKeepsTheOuterMomentum(t *testing.T) {
	root := t.TempDir()
	plain, err := pullDirectory(t, root, "plain", releasePackage(t, 0))
	if err != nil {
		t.Fatal(err)
	}
	for name, momentum := range map[string][]byte{
		"kept":      momentumFor(t, plain, "F32", 0),
		"bfloat16":  momentumFor(t, plain, "BF16", 0),
		"one-short": momentumFor(t, plain, "F32", 1),
	} {
		directory := releasePackage(t, 0)
		writePackage(t, directory, map[string][]byte{MomentumFile: momentum})
		pulled, err := pullDirectory(t, root, name, directory)
		if name != "kept" {
			if err == nil || !strings.Contains(err.Error(), MomentumFile) {
				t.Fatalf("%s: %v", name, err)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		digest := sha256.Sum256(momentum)
		if momentumOf(t, pulled) != hex.EncodeToString(digest[:]) || weightsOf(t, pulled) != weightsOf(t, plain) {
			t.Fatalf("pulled origin = %+v", pulled.Origin.Artifacts)
		}
	}
}

func TestOuterComposeValidation(t *testing.T) {
	parents := []ComposeMergeParent{{Model: "a"}, {Model: "b"}}
	good := ComposeOuter{Method: OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7, Previous: "c"}
	if err := (Compose{Kind: "waldo-model-compose", Schema: ComposeSchema, Base: &ComposeBase{Merge: parents, Outer: &good}}).Validate(); err != nil {
		t.Fatal(err)
	}
	for name, outer := range map[string]ComposeOuter{
		"method":       {Method: "adam", Momentum: 0.9, LearningRate: 0.7, Previous: "c"},
		"mu 1":         {Method: OuterMethodDiLoCo, Momentum: 1, LearningRate: 0.7, Previous: "c"},
		"mu below 0":   {Method: OuterMethodDiLoCo, Momentum: -0.1, LearningRate: 0.7, Previous: "c"},
		"lr 0":         {Method: OuterMethodDiLoCo, Momentum: 0.9, Previous: "c"},
		"lr above 2":   {Method: OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 2.5, Previous: "c"},
		"no previous":  {Method: OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7},
		"a parent":     {Method: OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7, Previous: "a"},
		"invalid name": {Method: OuterMethodDiLoCo, Momentum: 0.9, LearningRate: 0.7, Previous: "../c"},
	} {
		if err := (Compose{Kind: "waldo-model-compose", Schema: ComposeSchema, Base: &ComposeBase{Merge: parents, Outer: &outer}}).Validate(); err == nil {
			t.Fatalf("%s: compose accepted", name)
		}
	}
	if err := (Compose{Kind: "waldo-model-compose", Schema: ComposeSchema, Base: &ComposeBase{Model: "a", Outer: &good}, Stages: []Stage{lineageStage("one")}}).Validate(); err == nil {
		t.Fatal("an outer step without base.merge accepted")
	}
}
