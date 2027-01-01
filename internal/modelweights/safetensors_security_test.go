// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package modelweights

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadHeaderRejectsLengthBeyondFileBeforeAllocation(t *testing.T) {
	path := filepath.Join(t.TempDir(), "truncated.safetensors")
	data := make([]byte, 16)
	binary.LittleEndian.PutUint64(data[:8], 64<<20)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if _, _, err := readHeader(file); err == nil || !strings.Contains(err.Error(), "exceeds file size") {
		t.Fatalf("readHeader() error = %v", err)
	}
}

func TestReadHeaderRejectsFormatMaximum(t *testing.T) {
	path := filepath.Join(t.TempDir(), "oversized.safetensors")
	data := make([]byte, 8)
	binary.LittleEndian.PutUint64(data, maximumSafetensorsHeaderBytes+1)
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if _, _, err := readHeader(file); err == nil || !strings.Contains(err.Error(), "invalid Safetensors header length") {
		t.Fatalf("readHeader() error = %v", err)
	}
}
