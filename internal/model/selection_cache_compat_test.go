package model

import (
	"bytes"
	"os"
	"testing"

	"github.com/openwaldo/waldo/internal/training"
)

// The stage-selection cache is read by older binaries with strict JSON
// (readStrictJSON uses DisallowUnknownFields). The stored snapshot must not
// carry fields older builds do not know - retention is not part of
// evaluation selection (openwaldo/waldo#66 compat, reported by omribz156
// on the retention PR).
func TestStoreStageSelectionClearsRetentionForCrossVersionCache(t *testing.T) {
	dir := t.TempDir()
	builder := Builder{Root: dir}

	keep := int64(2)
	snapshot := training.StagePreflight{
		Kind:           training.StagePreflightKind,
		Schema:         training.StagePreflightSchema,
		IdentitySHA256: "b6e3a1f0c2d54e7f8899aabbccddeeff00112233445566778899aabbccddeeff",
		Parameters: training.ResolvedParameters{
			Steps:                12,
			KeepLastCheckpoints:  keep,
		},
	}
	if err := builder.storeStageSelection(snapshot); err != nil {
		t.Fatal(err)
	}

	// The in-memory snapshot must keep the caller's value.
	if snapshot.Parameters.KeepLastCheckpoints != keep {
		t.Fatalf("caller snapshot mutated: keep = %d, want %d", snapshot.Parameters.KeepLastCheckpoints, keep)
	}

	// The stored bytes must be readable by a strict decoder that does not
	// know the retention field, which is what older binaries do.
	path := builder.stageSelectionPath(snapshot.IdentitySHA256)
	if path == "" {
		t.Fatal("no stage-selection path for the test identity")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(raw, []byte("keep_last_checkpoints")) {
		t.Fatalf("stored selection snapshot still carries keep_last_checkpoints: %s", raw)
	}

	// Round-trip through the strict reader used by older builds.
	if _, _, err := builder.loadStageSelection(snapshot.IdentitySHA256); err != nil {
		t.Fatalf("cached selection rejected: %v", err)
	}
}
