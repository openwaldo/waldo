// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/parquet-go/parquet-go"
)

// A resumed external run must train on exactly what its run BOM pins. Each
// way the corpus, the records behind it, or the starting weights can change
// between attempts is refused before a new attempt starts, and each test case
// names the guard that refuses it:
//   - a different corpus BOM changes the plan, so the plan check refuses it
//     before the run's own corpus comparison is reached;
//   - different records under the same corpus BOM change the held-out set,
//     which only the run's evaluation-set comparison catches;
//   - changed starting weights fail their pinned SHA-256 when the
//     initialization is resolved, before the run's initialization comparison.
func TestExternalResumeRefusesChangedDataAndWeights(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(t *testing.T, b Builder, p PreparedStage) PreparedStage
		want   string
	}{
		{"corpus BOM", func(t *testing.T, b Builder, p PreparedStage) PreparedStage {
			p.BOM.Manifests = append(p.BOM.Manifests[:0:0], p.BOM.Manifests...)
			p.BOM.Manifests[0].Title = "Other"
			return p
		}, "external model plan differs; use a new model name or an external base"},
		{"records under the same corpus BOM", func(t *testing.T, b Builder, p PreparedStage) PreparedStage {
			var encoded bytes.Buffer
			writer := parquet.NewGenericWriter[shard.Row](&encoded)
			for _, text := range []string{strings.Repeat("different parquet fixture ", 8), strings.Repeat("another different fixture ", 8)} {
				if _, err := writer.Write([]shard.Row{{SHA256: record.TextHash(text), Kind: record.KindPretrain, Text: text, Source: "fixture", License: "CC0-1.0", Tokens: 128}}); err != nil {
					t.Fatal(err)
				}
			}
			if err := writer.Close(); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "other.parquet")
			if err := os.WriteFile(path, encoded.Bytes(), 0644); err != nil {
				t.Fatal(err)
			}
			p.Inputs = append(p.Inputs[:0:0], p.Inputs...)
			p.Inputs[0].Path = path
			return p
		}, "external resume parameters, execution or data changed"},
		{"starting weights", func(t *testing.T, b Builder, p PreparedStage) PreparedStage {
			i, err := Inspect(b.Root, "child")
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(i.Path, filepath.FromSlash(i.Model.Parent.Artifact.Path))
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			raw[len(raw)-1] ^= 0xff
			if err = os.Chmod(path, 0644); err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(path, raw, 0644); err != nil {
				t.Fatal(err)
			}
			return p
		}, "initialize from"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, c, p := externalLifecycleFixture(t)
			if _, err := b.Compose(context.Background(), "base", c, []PreparedStage{p}); err != nil {
				t.Fatal(err)
			}
			c.Base = &ComposeBase{Model: "base"}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			b.Progress = func(progress Progress) {
				if progress.Training != nil && progress.Training.Kind == "checkpoint" {
					cancel()
				}
			}
			if _, err := b.Compose(ctx, "child", c, []PreparedStage{p}); err == nil {
				t.Fatal("expected interruption")
			}
			b.Progress = nil
			interrupted, err := Inspect(b.Root, "child")
			if err != nil {
				t.Fatal(err)
			}
			changed := tc.change(t, b, p)
			if _, err = b.Compose(context.Background(), "child", c, []PreparedStage{changed}); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("resume with changed %s: %v, want %q", tc.name, err, tc.want)
			}
			after, err := Inspect(b.Root, "child")
			if tc.name == "starting weights" {
				// The tampered copy is the model's own pinned artifact, so the
				// model no longer inspects; nothing else may have changed.
				if err == nil {
					t.Fatal("tampered starting weights still inspect")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(after.Runs) != 1 || len(after.Runs[0].Attempts) != len(interrupted.Runs[0].Attempts) || after.Runs[0].State != interrupted.Runs[0].State {
				t.Fatalf("refused resume changed the run: %+v", after.Runs)
			}
		})
	}
}
