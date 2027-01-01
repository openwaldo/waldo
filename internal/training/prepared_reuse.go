// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"

	"github.com/openwaldo/waldo/internal/corpus"
)

// Preserve the original field order and encoding for existing run-bound caches.
type preparedCacheKey struct {
	RunBOM       string                `json:"run_bom_sha256"`
	Architecture string                `json:"architecture_sha256"`
	Objective    string                `json:"objective"`
	Conversation ConversationTransform `json:"conversation"`
	Tokenizer    TokenizerSpec         `json:"tokenizer"`
	Corpus       corpus.BOM            `json:"corpus_bom"`
	Parameters   ResolvedParameters    `json:"parameters"`
	Parallelism  Parallelism           `json:"parallelism"`
	Evaluation   EvaluationSet         `json:"evaluation_set"`
}

func preparedDigest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func (key preparedCacheKey) identity() string {
	data, err := json.Marshal(key)
	if err != nil {
		return ""
	}
	return preparedDigest(data)
}

// Only the run binding and base learning rate may vary. Include the actual
// ordered input pins as well as the corpus BOM, excluding local filenames.
func (key preparedCacheKey) payloadIdentity(request Request) string {
	key.RunBOM = ""
	key.Parameters.LearningRate = 0
	inputs := append([]Input(nil), request.Inputs...)
	for i := range inputs {
		inputs[i].Path = ""
	}
	data, err := json.Marshal(struct {
		Version     int
		Key         preparedCacheKey
		Inputs      []Input
		PreTokenize bool
	}{1, key, inputs, request.PreTokenize})
	if err != nil {
		return ""
	}
	return preparedDigest(data)
}

const preparedReferenceKind = "openwaldo-prepared-payload"

// A reference is a lookup hint, never an arbitrary path or a replacement for
// a run's own schema-3 manifest. Reconstruct the source key from the request.
type preparedReference struct {
	Kind           string  `json:"kind"`
	Schema         int     `json:"schema"`
	PayloadSHA256  string  `json:"payload_sha256"`
	RunBOMSHA256   string  `json:"run_bom_sha256"`
	LearningRate   float64 `json:"learning_rate"`
	ManifestSHA256 string  `json:"manifest_sha256"`
}

func (begin WorkerBegin) preparedDirectory() string {
	return filepath.Join(begin.PreparedCacheDirectory, begin.PreparedIdentity, fmt.Sprintf("node-%d", begin.DataNodeRank))
}

func (begin WorkerBegin) referencePath() string {
	return filepath.Join(begin.PreparedCacheDirectory, "by-payload", begin.preparedPayloadID, fmt.Sprintf("node-%d.json", begin.DataNodeRank))
}

func (begin WorkerBegin) publishReference(manifest []byte) error {
	if begin.preparedPayloadID == "" {
		return nil
	}
	ref := preparedReference{
		Kind: preparedReferenceKind, Schema: 1, PayloadSHA256: begin.preparedPayloadID,
		RunBOMSHA256: begin.PreparedBOMSHA256, LearningRate: begin.Parameters.LearningRate,
		ManifestSHA256: preparedDigest(manifest),
	}
	data, err := json.Marshal(ref)
	if err != nil {
		return err
	}
	path := begin.referencePath()
	file, err := os.CreateTemp(filepath.Dir(path), ".reference-*")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	_, writeErr := file.Write(data)
	if err := errors.Join(writeErr, file.Close()); err != nil {
		return err
	}
	return os.Rename(file.Name(), path)
}

// A nonblocking per-payload, per-node lock also protects stale directory
// cleanup. A contending trainer can still stream its records immediately.
func (begin WorkerBegin) lockPreparedCache() (*os.File, error) {
	path := begin.preparedDirectory() + ".lock"
	if begin.preparedPayloadID != "" {
		path = begin.referencePath() + ".lock"
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return nil, err
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		file.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, nil
		}
		return nil, err
	}
	return file, nil
}

func (begin WorkerBegin) loadManifest(world, local int) (preparedCacheManifest, error) {
	return loadPreparedCache(begin.preparedDirectory(), begin.PreparedIdentity, begin.PreparedBOMSHA256, begin.DataNodeRank, world, local, begin.Parameters.BatchSize/begin.Parameters.GradientAccumulation, false)
}

// The source is immutable. Link into a private directory, verify every
// linked chunk (even on resume), and publish a new run binding in one rename.
func (begin WorkerBegin) derivePreparedCache(ctx context.Context) (preparedCacheManifest, error) {
	var empty preparedCacheManifest
	if begin.preparedPayloadID == "" {
		return empty, nil
	}
	data, err := os.ReadFile(begin.referencePath())
	if os.IsNotExist(err) {
		return empty, nil
	}
	if err != nil {
		return empty, err
	}
	var ref preparedReference
	if err := json.Unmarshal(data, &ref); err != nil {
		return empty, err
	}
	if ref.Kind != preparedReferenceKind || ref.Schema != 1 || ref.PayloadSHA256 != begin.preparedPayloadID || !validPreparedSHA256(ref.RunBOMSHA256) || ref.LearningRate <= 0 {
		return empty, fmt.Errorf("invalid prepared payload reference")
	}
	key := *begin.preparedKey
	key.RunBOM, key.Parameters.LearningRate = ref.RunBOMSHA256, ref.LearningRate
	source := begin
	source.PreparedIdentity, source.PreparedBOMSHA256 = key.identity(), ref.RunBOMSHA256
	manifest, err := source.loadManifest(begin.Parallelism.WorldSize, begin.Parallelism.GPUsPerNode)
	if os.IsNotExist(err) {
		return empty, nil
	}
	if err != nil {
		return empty, err
	}
	if manifest.Schema != 3 || manifest.digest != ref.ManifestSHA256 {
		return empty, fmt.Errorf("prepared payload source manifest digest differs")
	}
	if manifest.exceeds(begin.PreparedCacheMaxBytes) {
		return empty, nil
	}
	writer, err := newPreparedCacheWriter(begin, manifest.WorldSize, manifest.GPUsPerNode)
	if err != nil {
		return empty, err
	}
	defer writer.Abort()
	var buffer []byte
	for _, chunk := range manifest.Chunks {
		if err := ctx.Err(); err != nil {
			return empty, err
		}
		target := filepath.Join(writer.temporary, chunk.Path)
		if err := os.Link(filepath.Join(source.preparedDirectory(), chunk.Path), target); err != nil {
			// A filesystem without hard links can build the stream normally.
			if errors.Is(err, syscall.EXDEV) || errors.Is(err, syscall.EOPNOTSUPP) || errors.Is(err, syscall.EPERM) {
				return empty, nil
			}
			return empty, err
		}
		buffer, err = readPreparedChunk(target, chunk, buffer)
		if err != nil {
			return empty, err
		}
	}
	if err := ctx.Err(); err != nil {
		return empty, err
	}
	manifest.Identity, manifest.BOMSHA256 = begin.PreparedIdentity, begin.PreparedBOMSHA256
	writer.manifest = manifest
	if err := writer.Commit(manifest.GlobalSequences); err != nil {
		return empty, err
	}
	return manifest, nil
}

func (manifest preparedCacheManifest) exceeds(limit int64) bool {
	if limit > 0 {
		for _, chunk := range manifest.Chunks {
			if chunk.Bytes > limit {
				return true
			}
			limit -= chunk.Bytes
		}
	}
	return false
}

// Probe for reuse before the launcher chooses between cached input and a
// foreground stream plus background build. A cold launch takes no writer lock.
func (begin WorkerBegin) tryPreparedReuse(ctx context.Context) (bool, error) {
	if begin.EvaluateOnly || (begin.Resume != nil && begin.Resume.Step == begin.Parameters.Steps) {
		return false, nil
	}
	if _, err := os.Stat(begin.referencePath()); os.IsNotExist(err) {
		return false, nil
	} else if err != nil {
		return false, err
	}
	manifest, _, err := openPreparedCache(ctx, begin, begin.Parallelism.WorldSize, begin.Parallelism.GPUsPerNode, false)
	return manifest.Schema != 0, err
}

// Check the exact binding first. If missing, serialize derivation and cold
// builds on the same per-node lock, rechecking after acquisition.
func openPreparedCache(ctx context.Context, begin WorkerBegin, world, local int, build bool) (preparedCacheManifest, *preparedCacheWriter, error) {
	var empty preparedCacheManifest
	disabled := &preparedCacheWriter{}
	if begin.PreparedCacheDirectory == "" || begin.PreparedIdentity == "" {
		return empty, disabled, nil
	}
	manifest, err := begin.loadManifest(world, local)
	if err == nil {
		if manifest.exceeds(begin.PreparedCacheMaxBytes) {
			return empty, disabled, nil
		}
		return manifest, disabled, nil
	}
	if os.IsNotExist(err) && nodeDirExists(begin.preparedDirectory()) {
		return empty, nil, fmt.Errorf("prepared cache is incomplete: %w", err)
	}
	if !os.IsNotExist(err) {
		return empty, nil, err
	}
	lock, err := begin.lockPreparedCache()
	if err != nil || lock == nil {
		return empty, disabled, err
	}
	defer func() {
		if lock != nil {
			lock.Close()
		}
	}()
	// Another writer may have committed between the lookup and lock.
	manifest, err = begin.loadManifest(world, local)
	if os.IsNotExist(err) && nodeDirExists(begin.preparedDirectory()) {
		return empty, nil, fmt.Errorf("prepared cache is incomplete: %w", err)
	}
	if os.IsNotExist(err) {
		manifest, err = begin.derivePreparedCache(ctx)
	}
	if err != nil {
		return empty, nil, err
	}
	if manifest.exceeds(begin.PreparedCacheMaxBytes) {
		return empty, disabled, nil
	}
	if manifest.Schema != 0 || !build {
		return manifest, disabled, nil
	}
	writer, err := newPreparedCacheWriter(begin, world, local)
	if err != nil {
		return empty, nil, err
	}
	writer.lock, lock = lock, nil
	writer.reference = &begin
	return empty, writer, nil
}
