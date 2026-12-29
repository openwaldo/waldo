// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestSingleGPUPreparedCacheBuildsAndSeeksOnResume(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{
		Steps:                3,
		BatchSize:            2,
		GradientAccumulation: 1,
		SequenceLength:       4,
		LearningRate:         0.001,
	})
	if err != nil {
		t.Fatal(err)
	}
	cacheDir := t.TempDir()
	// Enough raw text (byte tokenizer, PreTokenize: false) for >= 6 sequences of length 4.
	records := sliceRecordSource{
		{ID: "doc-1", Text: "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", Corpus: "corpus-a"},
	}

	// 1. Fresh single-GPU run builds the prepared cache in parallel.
	events := make(chan Event, 8)
	freshRequest := Request{
		RunBOMSHA256:           strings.Repeat("b", 64),
		Parameters:             parameters,
		Parallelism:            Parallelism{WorldSize: 1, GPUsPerNode: 1, DataPlane: DataPlaneLocal},
		Records:                records,
		PreparedCacheDirectory: cacheDir,
		PreparedCacheMaxBytes:  1 << 20,
		Report:                 func(event Event) { events <- event },
	}
	freshBegin := workerBeginFromRequest(freshRequest)
	foreground, stop, err := startPreparedCacheBuilder(context.Background(), freshRequest, freshBegin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if foreground.PreparedStream {
		t.Fatalf("fresh single-GPU run should not set PreparedStream")
	}
	if foreground.PreparedCacheDirectory != "" {
		t.Fatalf("fresh single-GPU foreground should clear PreparedCacheDirectory, got %q", foreground.PreparedCacheDirectory)
	}
	deadline := time.After(5 * time.Second)
	persisted := false
	for !persisted {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "persisted and indexed") {
				persisted = true
			}
		case <-deadline:
			t.Fatal("single-GPU parallel prepared cache did not complete")
		}
	}
	ready, err := preparedCacheReady(freshBegin)
	if err != nil || !ready {
		t.Fatalf("preparedCacheReady() = (%t, %v), want (true, nil)", ready, err)
	}

	// 2. Resumed single-GPU run at step 2 seeks directly to ordinal 4 without reading raw records.
	var resumeLogs []string
	resumeRequest := freshRequest
	resumeRequest.Resume = &ResumePoint{Step: 2, Tokens: 16}
	resumeRequest.Records = recordSourceFunc(func(context.Context, func(Record) error) error {
		t.Fatalf("direct-seek resume should not stream raw records when prepared cache is ready")
		return nil
	})
	resumeRequest.Report = func(event Event) { resumeLogs = append(resumeLogs, event.Message) }
	resumeBegin := workerBeginFromRequest(resumeRequest)
	resumedForeground, stopResume, err := startPreparedCacheBuilder(context.Background(), resumeRequest, resumeBegin)
	if err != nil {
		t.Fatal(err)
	}
	defer stopResume()
	if !resumedForeground.PreparedStream {
		t.Fatalf("resumed single-GPU run with ready cache must set PreparedStream=true")
	}
	foundSeekLog := false
	for _, msg := range resumeLogs {
		if strings.Contains(msg, "seeking directly to its indexed sequence boundary") {
			foundSeekLog = true
		}
	}
	if !foundSeekLog {
		t.Fatalf("expected direct-seek log message, got %v", resumeLogs)
	}

	var buffer bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &buffer, resumedForeground, resumeRequest.Records, nil); err != nil {
		t.Fatalf("WriteWorkerInput() error = %v", err)
	}
	var ordinals []int64
	var boundaries int
	var beginFrame *WorkerBegin
	scanner := bufio.NewScanner(&buffer)
	for scanner.Scan() {
		var frame WorkerInputFrame
		if err := json.Unmarshal(scanner.Bytes(), &frame); err != nil {
			t.Fatalf("unmarshal worker frame: %v", err)
		}
		switch frame.Kind {
		case "begin":
			beginFrame = frame.Begin
		case "sequence":
			ordinals = append(ordinals, frame.Sequence.Ordinal)
		case "micro_batch_end":
			boundaries++
		case "record":
			t.Fatalf("direct-seek resume must not emit raw record frames")
		}
	}
	if err := scanner.Err(); err != nil {
		t.Fatal(err)
	}
	if beginFrame == nil || !beginFrame.PreparedStream {
		t.Fatalf("begin frame missing prepared_stream=true: %+v", beginFrame)
	}
	if len(ordinals) != 2 || ordinals[0] != 4 || ordinals[1] != 5 {
		t.Fatalf("direct-seek ordinals = %v, want [4 5]", ordinals)
	}
	if boundaries != 1 {
		t.Fatalf("direct-seek micro_batch_end count = %d, want 1", boundaries)
	}
}

func TestSingleGPUResumeFallbackWithoutCacheBuildsCacheInBackground(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{
		Steps:                2,
		BatchSize:            2,
		GradientAccumulation: 1,
		SequenceLength:       4,
		LearningRate:         0.001,
	})
	if err != nil {
		t.Fatal(err)
	}
	cacheDir := t.TempDir()
	events := make(chan Event, 8)
	request := Request{
		RunBOMSHA256:           strings.Repeat("c", 64),
		Parameters:             parameters,
		Parallelism:            Parallelism{WorldSize: 1, GPUsPerNode: 1, DataPlane: DataPlaneLocal},
		Resume:                 &ResumePoint{Step: 1, Tokens: 8},
		Records:                sliceRecordSource{{ID: "doc-1", Text: "abcdefghijklmnopqrstuvwxyz0123456789", Corpus: "corpus-a"}},
		PreparedCacheDirectory: cacheDir,
		PreparedCacheMaxBytes:  1 << 20,
		Report:                 func(event Event) { events <- event },
	}
	begin := workerBeginFromRequest(request)
	foreground, stop, err := startPreparedCacheBuilder(context.Background(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if foreground.PreparedStream {
		t.Fatalf("resume without existing cache must fall back to PreparedStream=false")
	}
	deadline := time.After(5 * time.Second)
	sawFallback, sawPersisted := false, false
	for !(sawFallback && sawPersisted) {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "deterministically replaying the input prefix") {
				sawFallback = true
			}
			if strings.Contains(event.Message, "persisted and indexed") {
				sawPersisted = true
			}
		case <-deadline:
			t.Fatalf("timed out waiting for fallback=%t and background cache=%t", sawFallback, sawPersisted)
		}
	}
	ready, err := preparedCacheReady(begin)
	if err != nil || !ready {
		t.Fatalf("background cache after fallback resume ready=%t err=%v", ready, err)
	}
}

func TestEvaluateOnlySkipsPreparedCacheBuilder(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{
		Steps:          1,
		BatchSize:      2,
		SequenceLength: 4,
		LearningRate:   0.001,
	})
	if err != nil {
		t.Fatal(err)
	}
	request := Request{
		RunBOMSHA256:           strings.Repeat("d", 64),
		Parameters:             parameters,
		Parallelism:            Parallelism{WorldSize: 1, GPUsPerNode: 1, DataPlane: DataPlaneLocal},
		EvaluateOnly:           true,
		Records:                sliceRecordSource{{ID: "doc-1", Text: "abcdefghijklmnopqrstuvwxyz", Corpus: "corpus-a"}},
		PreparedCacheDirectory: t.TempDir(),
		PreparedCacheMaxBytes:  1 << 20,
	}
	begin := workerBeginFromRequest(request)
	foreground, stop, err := startPreparedCacheBuilder(context.Background(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if foreground.PreparedStream {
		t.Fatalf("evaluate-only run should not enable PreparedStream")
	}
	ready, err := preparedCacheReady(begin)
	if err != nil || ready {
		t.Fatalf("evaluate-only run should not build prepared cache: ready=%t err=%v", ready, err)
	}
}
