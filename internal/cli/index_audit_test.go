// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/corpus"
	waldoindex "github.com/openwaldo/waldo/internal/index"
	"github.com/openwaldo/waldo/internal/lookaside"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/openwaldo/waldo/internal/tokenizer"
	"github.com/openwaldo/waldo/internal/training"
)

func TestIndexAuditComparesStreamedShardTotalsWithManifest(t *testing.T) {
	root, objectPath, objectDigest, encodedBytes, tokens := writeAuditIndex(t)
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"index", "audit", root, "--workers", "2"}, &stdout, &stderr); code != 0 || !strings.Contains(stdout.String(), "VERIFIED") || !strings.Contains(stdout.String(), "ATTESTED:       1") {
		t.Fatalf("valid audit code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
	writeAuditManifest(t, root, objectPath, objectDigest, encodedBytes, tokens+1)
	stdout.Reset()
	stderr.Reset()
	if code := Run([]string{"index", "audit", root}, &stdout, &stderr); code != 1 || !strings.Contains(stderr.String(), "embedded BOM differs from its corpus pin") {
		t.Fatalf("mismatched audit code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
}

func TestIndexAuditAcceptsShardSharedByTwoCorpora(t *testing.T) {
	root := writeSharedShardIndex(t)
	for _, args := range [][]string{{"index", "audit", root}, {"index", "audit", root, "--deep"}} {
		var stdout, stderr bytes.Buffer
		if code := Run(args, &stdout, &stderr); code != 0 || !strings.Contains(stdout.String(), "VERIFIED") || !strings.Contains(stdout.String(), "SHARDS:         1\n") {
			t.Errorf("%v: code=%d stdout=%q stderr=%q", args[3:], code, stdout.String(), stderr.String())
		}
	}
}

func TestTrainingAuditAcceptsShardSharedByTwoCorpora(t *testing.T) {
	target, err := waldoindex.Resolve("", writeSharedShardIndex(t))
	if err != nil {
		t.Fatal(err)
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		t.Fatal(err)
	}
	bom, err := corpus.BuildBOM(context.Background(), []waldoindex.Target{target}, corpus.LicensePolicy{}, cache)
	if err != nil {
		t.Fatal(err)
	}
	stage := model.Stage{
		Name: "pretrain", Type: "pre-training", Objective: "causal-language-modeling", Corpora: []model.CorpusSelection{{Path: "."}},
		Parameters: training.Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001},
	}
	prepared, err := materializeModelStage(Context{Execution: context.Background()}, stage, bom, cache, io.Discard, true)
	if err != nil {
		t.Fatal(err)
	}
	if len(prepared.Inputs) != 1 || len(prepared.BOM.Shards) != 2 || prepared.BOM.Shards[1].Attestation == nil {
		t.Fatalf("prepared stage has %d inputs and shards %+v", len(prepared.Inputs), prepared.BOM.Shards)
	}
}

func writeSharedShardIndex(t *testing.T) string {
	t.Helper()
	root, _, _, _, _ := writeAuditIndex(t)
	manifest, err := os.ReadFile(filepath.Join(root, "tiny", "tiny.json"))
	if err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, filepath.Join(root, "index.json"), `{"kind":"index","schema": 1,"path":"","entries":[{"name":"tiny","type":"dir"},{"name":"twin","type":"dir"}]}`)
	writeCLIFile(t, filepath.Join(root, "twin", "index.json"), `{"kind":"index","schema": 1,"path":"twin","entries":[{"name":"twin.json","type":"manifest"}]}`)
	writeCLIFile(t, filepath.Join(root, "twin", "twin.json"), strings.Replace(string(manifest), `"name":"tiny", "title":"Tiny"`, `"name":"twin", "title":"Twin"`, 1))
	return root
}

func writeAuditIndex(t *testing.T) (root, objectPath, objectDigest string, encodedBytes, tokens int64) {
	t.Helper()
	root = t.TempDir()
	text := "index audit fixture"
	counter, err := tokenizer.Get(tokenizer.Default)
	if err != nil {
		t.Fatal(err)
	}
	tokens = int64(counter.Count(text))
	digest := sha256.Sum256([]byte(text))
	var encoded bytes.Buffer
	writer := shard.NewTextParquetWriter(&encoded)
	if _, err := writer.Write([]shard.TextRow{{ContentSHA256: digest, Text: text, Source: "fixture", License: "CC0-1.0", TokenCount: &tokens}}); err != nil {
		t.Fatal(err)
	}
	writer.SetKeyValueMetadata("waldo.records", "1")
	writer.SetKeyValueMetadata("waldo.tokens", fmt.Sprint(tokens))
	writer.SetKeyValueMetadata("waldo.content_bytes", fmt.Sprint(len(text)))
	writer.SetKeyValueMetadata("waldo.email_address_records", "0")
	writer.SetKeyValueMetadata("waldo.repetitive_content_records", "0")
	writer.SetKeyValueMetadata("waldo.boilerplate_content_records", "0")
	writer.SetKeyValueMetadata("waldo.privacy_redaction_policy", shard.PrivacyRedactionPolicy)
	writer.SetKeyValueMetadata("waldo.redacted_email_addresses", "0")
	writer.SetKeyValueMetadata("waldo.redacted_ip_addresses", "0")
	writer.SetKeyValueMetadata("waldo.redacted_phone_numbers", "0")
	writer.SetKeyValueMetadata("waldo.removed_mail_routing_headers", "0")
	writer.SetKeyValueMetadata("waldo.redacted_credentials", "0")
	writer.SetKeyValueMetadata("waldo.licenses", `["CC0-1.0"]`)
	bom, err := shard.EncodeBOM(shard.NewBOM(strings.Repeat("b", 64), tokenizer.Default, 1, tokens, int64(len(text)), []string{"CC0-1.0"}))
	if err != nil {
		t.Fatal(err)
	}
	writer.SetKeyValueMetadata(shard.BOMMetadataKey, bom)
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	objectHash := sha256.Sum256(encoded.Bytes())
	objectDigest = hex.EncodeToString(objectHash[:])
	objectPath = filepath.Join(root, "object.parquet")
	if err := os.WriteFile(objectPath, encoded.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, filepath.Join(root, "index.json"), `{"kind":"index","schema": 1,"path":"","entries":[{"name":"tiny","type":"dir"}]}`)
	writeCLIFile(t, filepath.Join(root, "tiny", "index.json"), `{"kind":"index","schema": 1,"path":"tiny","entries":[{"name":"tiny.json","type":"manifest"}]}`)
	writeAuditManifest(t, root, objectPath, objectDigest, int64(encoded.Len()), tokens)
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	if err := config.Save(config.Config{Lookaside: config.Lookaside{Scratch: t.TempDir()}}); err != nil {
		t.Fatal(err)
	}
	return root, objectPath, objectDigest, int64(encoded.Len()), tokens
}

func TestIndexAuditRejectsRetainedCacheSmallerThanSelection(t *testing.T) {
	cache, err := lookaside.NewCache(t.TempDir(), nil, lookaside.WithPersistentStorage(t.TempDir(), 20<<30))
	if err != nil {
		t.Fatal(err)
	}
	if err := validateAuditCacheCapacity(cache, 50<<30); err == nil || !strings.Contains(err.Error(), "requires 50.0 GiB") || !strings.Contains(err.Error(), "max-size is 20.0 GiB") {
		t.Fatalf("validateAuditCacheCapacity() error = %v", err)
	}
	if err := validateAuditCacheCapacity(cache, 20<<30); err != nil {
		t.Fatalf("exact capacity rejected: %v", err)
	}
	disposable, err := lookaside.NewCache(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateAuditCacheCapacity(disposable, 50<<30); err != nil {
		t.Fatalf("disposable cache rejected: %v", err)
	}
}

func writeAuditManifest(t *testing.T, root, objectPath, digest string, bytes, tokens int64) {
	t.Helper()
	manifest := fmt.Sprintf(`{
  "kind":"manifest", "schema":1, "name":"tiny", "title":"Tiny", "description":"Audit fixture.", "license":"CC0-1.0", "record_schema":2,
  "assessment":{"email_addresses":{"detector":"%s","records":0},"repetitive_content":{"detector":"%s","records":0},"boilerplate_content":{"detector":"%s","records":0}},
  "redaction":{"policy":"waldo/privacy-redaction-v1","names_retained":true,"email_addresses":0,"ip_addresses":0,"phone_numbers":0,"mail_routing_headers":0,"credentials":0},
  "sources":[{"name":"fixture","source":"Fixture","url":"https://example.invalid/audit","sha256":"%s"}],
  "converted_by":{"tool":"waldo","version":"test","profile":"text","recipe":"%s","tokenizer":"%s"},
  "shards":[{"url":%q,"sha256":%q,"sources":["fixture"],"docs":1,"tokens":%d,"bytes":%d,"assessment":{"email_addresses":{"detector":"%s","records":0},"repetitive_content":{"detector":"%s","records":0},"boilerplate_content":{"detector":"%s","records":0}},"redaction":{"policy":"waldo/privacy-redaction-v1","names_retained":true,"email_addresses":0,"ip_addresses":0,"phone_numbers":0,"mail_routing_headers":0,"credentials":0}}]
}`, shard.EmailDetector, shard.RepetitionDetector, shard.BoilerplateDetector, strings.Repeat("a", 64), shard.TextWriterRecipe, tokenizer.Default, objectPath, digest, tokens, bytes, shard.EmailDetector, shard.RepetitionDetector, shard.BoilerplateDetector)
	writeCLIFile(t, filepath.Join(root, "tiny", "tiny.json"), manifest)
}
