// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/corpus"
)

func reuseRequests(t *testing.T) (Request, Request) {
	t.Helper()
	parameters, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 4, GradientAccumulation: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	source := Request{
		Parameters: parameters, Objective: "causal-language-modeling",
		Parallelism:  Parallelism{WorldSize: 2, GPUsPerNode: 1, Nodes: 2, DataPlane: DataPlaneNodeLocal},
		RunBOMSHA256: strings.Repeat("a", 64), PreparedCacheDirectory: t.TempDir(),
	}
	source.Records = sliceRecordSource{{
		ID: "one", Corpus: "books",
		Tokens:   []int{3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
		LossMask: []bool{true, true, false, true, true, true, true, true, true, true, true, true, true, true, true},
	}}
	source.BOM.Paths = []string{"books"}
	source.Inputs = []Input{{SHA256: strings.Repeat("c", 64), Corpus: "books", Path: "/source/shard"}}
	target := source
	target.Parameters.LearningRate /= 4
	target.RunBOMSHA256 = strings.Repeat("b", 64)
	target.Inputs = append([]Input(nil), source.Inputs...)
	target.Inputs[0].Path = "/other/shard"
	target.Records = refusingRecordSource{}
	return source, target
}

func preparedTestDirectory(r Request) string {
	return filepath.Join(r.PreparedCacheDirectory, workerBeginFromRequest(r).PreparedIdentity, "node-0")
}

func TestPreparedReuseLearningRateOnly(t *testing.T) {
	source, target := reuseRequests(t)
	var first, second bytes.Buffer
	if err := WriteWorkerInput(t.Context(), &first, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	original, err := os.ReadFile(filepath.Join(preparedTestDirectory(source), "MANIFEST.json"))
	if err != nil {
		t.Fatal(err)
	}
	begin, stop, err := startPreparedCacheBuilder(t.Context(), target, workerBeginFromRequest(target))
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if err := WriteWorkerInput(t.Context(), &second, begin, target.Records, nil); err != nil {
		t.Fatal(err)
	}
	_, firstPayload, _ := bytes.Cut(first.Bytes(), []byte("\n"))
	targetHeader, secondPayload, _ := bytes.Cut(second.Bytes(), []byte("\n"))
	if !bytes.Equal(firstPayload, secondPayload) || !bytes.Contains(targetHeader, []byte(`"learning_rate":0.00025`)) {
		t.Fatalf("different payload or wrong LR:\n%s\n%s", first.String(), second.String())
	}
	if preparedTestDirectory(source) == preparedTestDirectory(target) {
		t.Fatal("run-specific identities were collapsed")
	}
	for _, req := range []Request{source, target} {
		data, err := os.ReadFile(filepath.Join(preparedTestDirectory(req), "MANIFEST.json"))
		if err != nil {
			t.Fatal(err)
		}
		var m preparedCacheManifest
		if err := json.Unmarshal(data, &m); err != nil {
			t.Fatal(err)
		}
		if m.Identity != workerBeginFromRequest(req).PreparedIdentity || m.BOMSHA256 != req.RunBOMSHA256 || m.Schema != 3 {
			t.Fatalf("incorrect binding: %+v", m)
		}
		if req.RunBOMSHA256 == source.RunBOMSHA256 && !bytes.Equal(original, data) {
			t.Fatal("source manifest changed")
		}
	}
	a, err := os.Stat(filepath.Join(preparedTestDirectory(source), "chunk-000000.bin"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.Stat(filepath.Join(preparedTestDirectory(target), "chunk-000000.bin"))
	if err != nil || !os.SameFile(a, b) {
		t.Fatalf("chunks were not shared: %v", err)
	}
	// After publication the target must work independently of the source.
	if err := os.RemoveAll(preparedTestDirectory(source)); err != nil {
		t.Fatal(err)
	}
	target.Resume = &ResumePoint{Step: 1}
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(target), target.Records, nil); err != nil {
		t.Fatal(err)
	}
}

func TestPreparedReuseRejectsChangedDependencies(t *testing.T) {
	source, target := reuseRequests(t)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*Request){
		"corpus":       func(r *Request) { r.BOM.Paths = []string{"other"} },
		"filter":       func(r *Request) { r.BOM.RecordFilter = &corpus.RecordFilterPolicy{Schema: 1} },
		"shard":        func(r *Request) { r.Inputs = []Input{{SHA256: strings.Repeat("d", 64), Corpus: "books"}} },
		"held out":     func(r *Request) { r.EvaluationSet.SHA256 = strings.Repeat("e", 64) },
		"architecture": func(r *Request) { r.ArchitectureSHA256 = strings.Repeat("f", 64) },
		"tokenizer":    func(r *Request) { r.Tokenizer = TokenizerSpec{Name: "other"} },
		"objective":    func(r *Request) { r.Objective = "assistant-response-modeling" },
		"template":     func(r *Request) { r.Conversation.Template = "other" },
		"mask":         func(r *Request) { r.Conversation.SupervisedRoles = []string{"assistant"} },
		"optimizer":    func(r *Request) { r.Parameters.Optimizer.WeightDecay = 0.02 },
		"seed":         func(r *Request) { r.Parameters.Seed++ },
		"order":        func(r *Request) { r.Parameters.Data.Order = "other" },
		"packing":      func(r *Request) { r.Parameters.Data.Packing = "other" },
		"sequence":     func(r *Request) { r.Parameters.SequenceLength++ },
		"horizon":      func(r *Request) { r.Parameters.Steps++ },
		"batch":        func(r *Request) { r.Parameters.BatchSize *= 2 },
		"accumulation": func(r *Request) { r.Parameters.GradientAccumulation = 1 },
		"rank":         func(r *Request) { r.DataNodeRank = 1 },
		"topology":     func(r *Request) { r.Parallelism.GPUsPerNode = 2; r.Parallelism.Nodes = 1 },
	} {
		t.Run(name, func(t *testing.T) {
			req := target
			change(&req)
			err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(req), req.Records, nil)
			if err == nil || !strings.Contains(err.Error(), "should not be reopened") {
				t.Fatalf("expected cache miss, got %v", err)
			}
		})
	}
}

func TestPreparedReuseVerifiesEntireSourceBeforePublishing(t *testing.T) {
	saved := preparedChunkLimit
	preparedChunkLimit = 80
	t.Cleanup(func() { preparedChunkLimit = saved })
	source, target := reuseRequests(t)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(preparedTestDirectory(source), "chunk-000000.bin")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	data[24] ^= 1
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	target.Resume = &ResumePoint{Step: 1}
	var out bytes.Buffer
	err = WriteWorkerInput(t.Context(), &out, workerBeginFromRequest(target), target.Records, nil)
	if err == nil || !strings.Contains(err.Error(), "digest") || strings.Contains(out.String(), `"kind":"sequence"`) {
		t.Fatalf("invalid source accepted or not verified: %v %s", err, out.String())
	}
	if _, err := os.Stat(preparedTestDirectory(target)); !os.IsNotExist(err) {
		t.Fatal("published unverified cache")
	}
}

func TestPreparedConcurrentWriterPreservesActiveBuild(t *testing.T) {
	req, _ := reuseRequests(t)
	begin := workerBeginFromRequest(req)
	started, release := make(chan struct{}), make(chan struct{})
	result := make(chan error, 1)
	go func() {
		result <- WriteWorkerInput(t.Context(), io.Discard, begin, recordSourceFunc(func(ctx context.Context, consume func(Record) error) error {
			close(started)
			<-release
			return req.Records.Stream(ctx, consume)
		}), nil)
	}()
	select {
	case <-started:
	case err := <-result:
		t.Fatalf("builder stopped early: %v", err)
	}
	// Training can stream on the fly while another writer owns this payload.
	err := WriteWorkerInput(t.Context(), io.Discard, begin, req.Records, nil)
	close(release)
	if first := <-result; first != nil || err != nil {
		t.Fatalf("writers interfered: first=%v second=%v", first, err)
	}
	if err := WriteWorkerInput(t.Context(), io.Discard, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
}

func TestPreparedRejectsCorruptionBeforeEmittingAnyChunkFrames(t *testing.T) {
	source, _ := reuseRequests(t)
	begin := workerBeginFromRequest(source)
	if err := WriteWorkerInput(t.Context(), io.Discard, begin, source.Records, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(preparedTestDirectory(source), "chunk-000000.bin")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	data[24] ^= 1
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	err = WriteWorkerInput(t.Context(), &out, begin, refusingRecordSource{}, nil)
	if err == nil || strings.Contains(out.String(), `"kind":"sequence"`) {
		t.Fatalf("emitted unverified chunk: %v %s", err, out.String())
	}
}

func TestPreparedReuseRespectsTargetBudget(t *testing.T) {
	source, target := reuseRequests(t)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	target.PreparedCacheMaxBytes = 1
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(target), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(preparedTestDirectory(target)); !os.IsNotExist(err) {
		t.Fatal("published over-budget target")
	}
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
}

func TestPreparedReuseBindsReferenceToSourceManifest(t *testing.T) {
	source, target := reuseRequests(t)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(preparedTestDirectory(source), "MANIFEST.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	// Even a syntactically valid change to the source must invalidate derivation.
	if err := os.WriteFile(path, append(data, ' '), 0600); err != nil {
		t.Fatal(err)
	}
	err = WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(target), target.Records, nil)
	if err == nil || !strings.Contains(err.Error(), "manifest digest") {
		t.Fatalf("wrong source manifest accepted: %v", err)
	}
	if _, err := os.Stat(preparedTestDirectory(target)); !os.IsNotExist(err) {
		t.Fatal("published mismatched source")
	}
}

func TestPreparedReuseCanceledDerivationLeavesNoBinding(t *testing.T) {
	source, target := reuseRequests(t)
	if err := WriteWorkerInput(t.Context(), io.Discard, workerBeginFromRequest(source), source.Records, nil); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	begin := workerBeginFromRequest(target)
	if err := WriteWorkerInput(ctx, io.Discard, begin, target.Records, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled derivation returned %v", err)
	}
	entries, err := os.ReadDir(filepath.Dir(preparedTestDirectory(target)))
	if err != nil && !os.IsNotExist(err) || len(entries) != 0 {
		t.Fatalf("partial publication after cancellation: %v %v", entries, err)
	}
	if err := WriteWorkerInput(t.Context(), io.Discard, begin, target.Records, nil); err != nil {
		t.Fatal(err)
	}
}
