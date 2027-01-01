package training

// Regression tests for the partial-prepared-cache corruption gate
// (omribz156's PR #84 report): a missing MANIFEST.json or chunk file must
// surface as a loud error, not a silent cache miss; ENOENT is a miss only
// when the whole node directory is absent.
import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNodeDirExists(t *testing.T) {
	dir := t.TempDir()
	if !nodeDirExists(dir) {
		t.Fatal("existing directory reported absent")
	}
	missing := filepath.Join(dir, "nope")
	if nodeDirExists(missing) {
		t.Fatal("missing directory reported present")
	}
	// a FILE at the path is not a directory: the load will fail loudly,
	// but nodeDirExists reports presence so the corruption path is taken.
	file := filepath.Join(dir, "asfile")
	if err := os.WriteFile(file, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if !nodeDirExists(file) {
		t.Fatal("file-at-path reported absent (presence = loud-corruption path)")
	}
}

func TestPreparedCacheReadyRejectsPartialCache(t *testing.T) {
	base := t.TempDir()
	node := filepath.Join(base, "ident", "node-0")
	if err := os.MkdirAll(node, 0o755); err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{
		PreparedCacheDirectory: base,
		PreparedIdentity:       "ident",
		PreparedBOMSHA256:      strings.Repeat("a", 64),
		DataNodeRank:           0,
		Parameters:             ResolvedParameters{BatchSize: 2, GradientAccumulation: 1},
	}
	// the node dir exists, the MANIFEST is gone: the corruption case =
	// the LOUD error, not the silent miss
	_, err := preparedCacheReady(begin)
	if err == nil {
		t.Fatal("partial cache (missing MANIFEST) treated as cache miss; want loud error")
	}
	if !errors.Is(err, os.ErrNotExist) && !os.IsNotExist(errors.Unwrap(err)) {
		t.Logf("note: error wraps: %v", err)
	}
	// the whole node dir gone = the honest cache miss
	if err := os.RemoveAll(node); err != nil {
		t.Fatal(err)
	}
	ready, err := preparedCacheReady(begin)
	if err != nil {
		t.Fatalf("absent node dir should be a clean cache miss, got: %v", err)
	}
	if ready {
		t.Fatal("absent node dir reported ready")
	}
}

func TestOpenPreparedCacheRejectsPartialCache(t *testing.T) {
	base := t.TempDir()
	node := filepath.Join(base, "ident", "node-0")
	if err := os.MkdirAll(node, 0o755); err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{
		PreparedCacheDirectory: base,
		PreparedIdentity:       "ident",
		PreparedBOMSHA256:      strings.Repeat("a", 64),
		DataNodeRank:           0,
		Parameters:             ResolvedParameters{BatchSize: 2, GradientAccumulation: 1},
	}
	// The same corruption class through the cache-open path must fail before
	// the foreground stream or background builder starts.
	_, writer, err := openPreparedCache(context.Background(), begin, 1, 1, true)
	if err == nil {
		writer.Abort()
		t.Fatal("partial cache opened silently; want loud error")
	}
	// the absent dir = the clean miss
	if err := os.RemoveAll(node); err != nil {
		t.Fatal(err)
	}
	manifest, writer, err := openPreparedCache(context.Background(), begin, 1, 1, true)
	if err != nil {
		t.Fatalf("absent node dir should be a clean cache miss, got: %v", err)
	}
	defer writer.Abort()
	if manifest.Schema != 0 || !writer.enabled {
		t.Fatalf("absent node dir should start a clean build: manifest schema %d, writer enabled %v", manifest.Schema, writer.enabled)
	}
}
