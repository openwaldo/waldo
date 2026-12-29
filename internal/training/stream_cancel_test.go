// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

//go:build unix

package training

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"syscall"
	"testing"
	"time"
)

func TestBalancedStreamCanceledContextDoesNotWaitForShard(t *testing.T) {
	dir := t.TempDir()
	fifoPath := filepath.Join(dir, "blocked-shard.parquet")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatalf("mkfifo: %v", err)
	}

	source := &canonicalRecordSource{
		inputs: []Input{
			{Corpus: "corpus-a", Path: fifoPath, SHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
			{Corpus: "corpus-b", Path: fifoPath, SHA256: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
		},
		balanced:    true,
		epochs:      1,
		buffer:      8,
		bufferBytes: 4096,
	}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	done := make(chan error, 1)
	go func() {
		done <- source.Stream(ctx, func(Record) error { return nil })
	}()

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Stream error = %v, want context.Canceled", err)
		}
	case <-time.After(500 * time.Millisecond):
		// Unblock FIFO so cleanup does not hang.
		if f, err := os.OpenFile(fifoPath, os.O_WRONLY|syscall.O_NONBLOCK, 0); err == nil {
			_ = f.Close()
		}
		t.Fatal("already-canceled canonical balanced stream blocked waiting on shard producer")
	}
}

func TestBalancedStreamCancelsWhileWaitingForProducerHead(t *testing.T) {
	dir := t.TempDir()
	fifoPath := filepath.Join(dir, "slow-shard.parquet")
	if err := syscall.Mkfifo(fifoPath, 0o600); err != nil {
		t.Fatalf("mkfifo: %v", err)
	}

	source := &canonicalRecordSource{
		inputs: []Input{
			{Corpus: "corpus-a", Path: fifoPath, SHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
		},
		balanced:    true,
		epochs:      1,
		buffer:      8,
		bufferBytes: 4096,
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() {
		done <- source.Stream(ctx, func(Record) error { return nil })
	}()

	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Stream error = %v, want context.Canceled", err)
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("canonical balanced stream did not return promptly after context cancellation")
	}

	// Release blocked open(O_RDONLY) in the producer goroutine so it exits cleanly.
	unblock := make(chan struct{})
	go func() {
		defer close(unblock)
		if f, err := os.OpenFile(fifoPath, os.O_WRONLY, 0); err == nil {
			_ = f.Close()
		}
	}()
	select {
	case <-unblock:
	case <-time.After(500 * time.Millisecond):
	}
}
