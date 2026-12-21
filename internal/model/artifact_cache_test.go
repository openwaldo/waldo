// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openwaldo/waldo/internal/training"
)

// One process verifies a file once while it stays as it was: the ancestor search inspects each model's weights many
// times over. A file changed since, by its size or time, is read and hashed again.
func TestVerifyArtifactFileHashesAnUnchangedFileOnce(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.safetensors")
	write := func(text string, at time.Time) training.Artifact {
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(path, at, at); err != nil {
			t.Fatal(err)
		}
		digest := sha256.Sum256([]byte(text))
		return training.Artifact{Path: "model.safetensors", SHA256: hex.EncodeToString(digest[:]), Bytes: int64(len(text))}
	}
	at := time.Date(2026, 12, 21, 10, 0, 0, 0, time.UTC)
	artifact := write("weights", at)
	if err := VerifyArtifactFile(path, artifact); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0); err != nil {
		t.Fatal(err)
	}
	if err := VerifyArtifactFile(path, artifact); err != nil {
		t.Fatalf("an unchanged file was read again: %v", err)
	}
	if err := os.Chmod(path, 0o644); err != nil {
		t.Fatal(err)
	}
	write("WEIGHTS", at.Add(time.Second))
	if err := VerifyArtifactFile(path, artifact); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("a changed file passed on its earlier hash: %v", err)
	}
}
