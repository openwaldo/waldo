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

func TestCanceledBalancedStreamDoesNotWaitForBlockedShard(t *testing.T) {
	directory := t.TempDir()
	blocked := filepath.Join(directory, "blocked.parquet")
	started := filepath.Join(directory, "started.parquet")
	for _, path := range []string{blocked, started} {
		if err := syscall.Mkfifo(path, 0o600); err != nil {
			t.Skipf("named pipes are unavailable: %v", err)
		}
	}
	inputs := []Input{
		{Path: blocked, SHA256: "a", Corpus: "corpus-a"},
		{Path: started, SHA256: "b", Corpus: "corpus-b"},
	}
	source, err := NewCanonicalRecordSource(inputs, cancellationTestParameters(t, BalancedProfile))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	opened := make(chan *os.File, 1)
	go func() {
		writer, err := os.OpenFile(started, os.O_WRONLY, 0)
		if err != nil {
			close(opened)
			return
		}
		opened <- writer
	}()
	result := make(chan error, 1)
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		result <- source.Stream(ctx, func(Record) error { return nil })
	}()
	t.Cleanup(func() {
		releaseBlockedReader(blocked)
		<-finished
	})

	select {
	case writer, ok := <-opened:
		if !ok {
			t.Fatal("open the second corpus pipe for writing")
		}
		t.Cleanup(func() { writer.Close() })
	case <-time.After(10 * time.Second):
		t.Fatal("the second corpus producer never opened its shard")
	}
	cancel()
	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("Stream() error = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Error("a canceled balanced stream is still waiting for the first corpus producer")
	}
}

func releaseBlockedReader(path string) {
	deadline := time.Now().Add(time.Second)
	for {
		writer, err := os.OpenFile(path, os.O_WRONLY|syscall.O_NONBLOCK, 0)
		if err == nil {
			writer.Close()
			return
		}
		if !errors.Is(err, syscall.ENXIO) || time.Now().After(deadline) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}
