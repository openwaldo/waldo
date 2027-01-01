// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package ingest

import (
	"context"
	"path/filepath"
	"strings"
	"testing"
)

func TestSeparatedTextPreservesLogicalRecords(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stories.txt")
	writeFixture(t, path, "\nFirst story.\n<|endoftext|>\nSecond story.\n<|endoftext|>")
	profile := InputProfile{Type: ProfileSeparatedText, Separator: "<|endoftext|>", OnEmpty: "skip"}
	rows := collectMappedRows(t, mappedFixturePlan(t, path, profile))
	if len(rows) != 2 || rows[0].Text != "First story.\n" || rows[1].Text != "Second story.\n" {
		t.Fatalf("rows = %+v", rows)
	}
	if rows[0].Source == rows[1].Source {
		t.Fatalf("record source identities are not distinct: %q", rows[0].Source)
	}
}

func TestSeparatedTextRejectsOversizedRecord(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stories.txt")
	writeFixture(t, path, "too-long<END>ok")
	plan := mappedFixturePlan(t, path, InputProfile{Type: ProfileSeparatedText, Separator: "<END>"})
	plan.Writer.RecordMaximumBytes = 4
	plan.Writer.AdapterBatchBytes = 4
	if err := StreamCanonicalTextBatches(context.Background(), plan, func(TextBatch) error { return nil }); err == nil {
		t.Fatal("oversized separated record was accepted")
	}
}

func TestSeparatedTextPaddedRecordLimit(t *testing.T) {
	const limit = 64 << 10
	text := strings.Repeat("x", limit)
	for _, sep := range []string{"|", "雪🚉", strings.Repeat("é", 512)} {
		for _, suffix := range []string{"", sep} {
			for _, tc := range []struct {
				name, raw string
				valid     bool
			}{
				{"leading space", " " + text, true},
				{"Unicode boundary", text + "\u2003", true},
				{"over text limit", text + "x", false},
				{"at raw limit", text + strings.Repeat(" ", 1<<20), true},
				{"over raw limit", text + strings.Repeat(" ", (1<<20)+1), false},
			} {
				path := filepath.Join(t.TempDir(), "stories.txt")
				writeFixture(t, path, tc.raw+suffix)
				plan := mappedFixturePlan(t, path, InputProfile{Type: ProfileSeparatedText, Separator: sep})
				plan.Writer.RecordMaximumBytes = limit
				plan.Writer.AdapterBatchBytes = limit
				var rows []string
				err := StreamCanonicalTextBatches(context.Background(), plan, func(batch TextBatch) error {
					for _, row := range batch.Rows {
						rows = append(rows, row.Text)
					}
					return nil
				})
				if tc.valid {
					if err != nil || len(rows) != 1 || rows[0] != text+"\n" {
						t.Errorf("%s: separator bytes=%d terminated=%t rows=%d err=%v", tc.name, len(sep), suffix != "", len(rows), err)
					}
				} else if err == nil || len(rows) != 0 {
					t.Errorf("%s: separator bytes=%d terminated=%t accepted oversized record", tc.name, len(sep), suffix != "")
				}
			}
		}
	}
}
