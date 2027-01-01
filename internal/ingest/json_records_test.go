// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package ingest

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func writeRecordsFixture(t *testing.T, contents string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "table.json")
	if err := os.WriteFile(path, []byte(contents), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func recordsProfile(records string) InputProfile {
	return InputProfile{Format: "json", Type: ProfileRecordMap, Records: records, Fields: ProfileFields{
		Text: []string{"task"}, Meta: map[string]string{"code": "code"},
	}}
}

func mappedRowsError(plan Plan) error {
	return StreamCanonicalTextBatches(context.Background(), plan, func(TextBatch) error { return nil })
}

func TestJSONRecordsStreamsArrayInsideTopLevelObject(t *testing.T) {
	path := writeRecordsFixture(t, `{
  "table_id": "tasks",
  "column": [{"column_id": "code"}, {"column_id": "task"}],
  "row": [
    {"code": "11-1011.00", "task": "Direct budget activities."},
    {"code": "11-1011.03", "task": "Coordinate sustainability plans."}
  ],
  "trailer": {"nested": [1, 2, {"deep": "value"}]}
}`)
	plan := mappedFixturePlan(t, path, recordsProfile("row"))
	rows := collectMappedRows(t, plan)
	if len(rows) != 2 || rows[0].Text != "Direct budget activities." || rows[1].Text != "Coordinate sustainability plans." {
		t.Fatalf("rows = %+v", rows)
	}
	sha := plan.Inputs[0].Artifact.SHA256
	if rows[0].Source != "sha256:"+sha+"#record=1" || rows[1].Source != "sha256:"+sha+"#record=2" {
		t.Fatalf("sources = %q, %q", rows[0].Source, rows[1].Source)
	}
	if rows[0].Meta == nil || *rows[0].Meta != `{"code":"11-1011.00"}` {
		t.Fatalf("meta = %v", rows[0].Meta)
	}
}

func TestJSONRecordsFollowsNestedPath(t *testing.T) {
	path := writeRecordsFixture(t, `{"meta":{"items":"not this"},"data":{"skip":[{"task":"no"}],"items":[{"task":"one"},{"task":"two"}],"after":true}}`)
	rows := collectMappedRows(t, mappedFixturePlan(t, path, recordsProfile("data.items")))
	if len(rows) != 2 || rows[0].Text != "one" || rows[1].Text != "two" {
		t.Fatalf("rows = %+v", rows)
	}
}

func TestJSONRecordsAppliesPerElementPolicies(t *testing.T) {
	path := writeRecordsFixture(t, `{"row":[{"task":"kept"},{"task":""},{"task":"also kept"}]}`)
	profile := recordsProfile("row")
	profile.OnEmpty = "skip"
	plan := mappedFixturePlan(t, path, profile)
	var rows, rejected int64
	if err := StreamCanonicalTextBatches(context.Background(), plan, func(batch TextBatch) error {
		rows += int64(len(batch.Rows))
		rejected += batch.RejectedDocs
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if rows != 2 || rejected != 1 {
		t.Fatalf("rows = %d, rejected = %d", rows, rejected)
	}
}

func TestJSONRecordsRejectsMalformedShapes(t *testing.T) {
	for name, test := range map[string]struct {
		records, contents, want string
	}{
		"top-level array":     {"row", `[{"task":"one"}]`, "requires a top-level JSON object"},
		"missing key":         {"row", `{"rows":[{"task":"one"}]}`, `records path "row" is absent`},
		"missing nested key":  {"data.row", `{"data":{"rows":[]}}`, `records path "data.row" is absent`},
		"intermediate scalar": {"data.row", `{"data":"row"}`, "traverses non-object key"},
		"intermediate array":  {"data.row", `{"data":[{"row":[]}]}`, "traverses non-object key"},
		"null target":         {"row", `{"row":null}`, "does not name an array"},
		"scalar target":       {"row", `{"row":"text"}`, "does not name an array"},
		"object target":       {"row", `{"row":{"task":"one"}}`, "does not name an array"},
		"empty array":         {"row", `{"row":[]}`, "contains no records"},
		"non-object element":  {"row", `{"row":[{"task":"one"},"two"]}`, "JSON record 2 must be an object"},
		"duplicate path key":  {"row", `{"row":[{"task":"one"}],"row":[{"task":"two"}]}`, `duplicate key "row"`},
		"duplicate sibling":   {"row", `{"id":1,"id":2,"row":[{"task":"one"}]}`, `duplicate key "id"`},
		"malformed after":     {"row", `{"row":[{"task":"one"}],"after":[1,}`, "invalid character"},
		"second value":        {"row", `{"row":[{"task":"one"}]} {"row":[]}`, "more than one top-level value"},
		"unterminated object": {"row", `{"row":[{"task":"one"}]`, "EOF"},
	} {
		t.Run(name, func(t *testing.T) {
			// Trailing whitespace pushes the file past the probe window so the
			// streaming reader, not the probe, must reject the shape.
			path := writeRecordsFixture(t, test.contents+strings.Repeat(" ", probeBytes+1))
			err := mappedRowsError(mappedFixturePlan(t, path, recordsProfile(test.records)))
			if name == "unterminated object" {
				var syntaxErr *json.SyntaxError
				if err == nil || (!errors.Is(err, io.EOF) && !errors.As(err, &syntaxErr)) {
					t.Fatalf("error = %v, want EOF or JSON syntax error", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error = %v, want %q", err, test.want)
			}
		})
	}
}

func TestJSONRecordsProfileValidation(t *testing.T) {
	valid := recordsProfile("data.items")
	if err := valid.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, profile := range map[string]InputProfile{
		"jsonl format":      {Format: "jsonl", Type: ProfileRecordMap, Records: "row", Fields: ProfileFields{Text: []string{"task"}}},
		"parquet format":    {Format: "parquet", Type: ProfileRecordMap, Records: "row", Fields: ProfileFields{Text: []string{"task"}}},
		"no type":           {Format: "json", Records: "row"},
		"non-record type":   {Format: "text", Type: ProfileSeparatedText, Separator: "--", Records: "row"},
		"empty segment":     recordsProfile("data..items"),
		"leading dot":       recordsProfile(".row"),
		"array expansion":   recordsProfile("row[]"),
		"embedded brackets": recordsProfile("ro[w]"),
	} {
		t.Run(name, func(t *testing.T) {
			if err := profile.Validate(); err == nil {
				t.Fatalf("profile %+v was accepted", profile)
			}
		})
	}
}

func TestJSONRecordsRejectsDetectedNonJSONInput(t *testing.T) {
	path := filepath.Join(t.TempDir(), "rows.jsonl")
	if err := os.WriteFile(path, []byte("{\"task\":\"one\"}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	probe, err := ProbePaths(context.Background(), []string{path})
	if err != nil {
		t.Fatal(err)
	}
	profile := recordsProfile("row")
	profile.Format = ""
	_, err = NewPlan(probe, PlanRequest{
		Destination: "core/mapped", Title: "Mapped", License: "CC0-1.0",
		Source:  PlanSource{Name: "mapped", URL: "https://example.test", Category: "public-dataset"},
		Profile: profile,
	})
	if err == nil || !strings.Contains(err.Error(), "records requires JSON input") {
		t.Fatalf("error = %v", err)
	}
}

func TestJSONRecordsLeavesExistingProfileEncodingUnchanged(t *testing.T) {
	profile := InputProfile{Format: "json", Type: ProfileRecordMap, Fields: ProfileFields{Text: []string{"text"}}}
	encoded, err := json.Marshal(profile)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(encoded), "records") {
		t.Fatalf("profile without records encodes the field: %s", encoded)
	}
	var decoded InputProfile
	decoder := json.NewDecoder(strings.NewReader(`{"format":"json","type":"record-map","records":"row","fields":{"text":["task"]}}`))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&decoded); err != nil || decoded.Records != "row" {
		t.Fatalf("decoded = %+v, err = %v", decoded, err)
	}
}

// TestJSONRecordsStreamsLargeEnvelopeWithBoundedMemory covers a file whose
// envelope is larger than the default 64 MiB record bound. Without records the
// whole object is one record and fails; with records each element streams.
func TestJSONRecordsStreamsLargeEnvelopeWithBoundedMemory(t *testing.T) {
	if testing.Short() {
		t.Skip("writes an 80 MiB fixture")
	}
	path := filepath.Join(t.TempDir(), "large.json")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writer := bufio.NewWriterSize(file, 1<<20)
	filler := strings.Repeat("x", 4000)
	fmt.Fprintf(writer, `{"table_id":"large","padding":%q,"row":[`, strings.Repeat("p", 1<<20))
	const rows = 20_000
	for index := 0; index < rows; index++ {
		if index > 0 {
			writer.WriteByte(',')
		}
		fmt.Fprintf(writer, `{"code":"%06d","task":"task %d %s"}`, index, index, filler)
	}
	writer.WriteString(`]}`)
	if err := writer.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Size() <= 64<<20 {
		t.Fatalf("fixture is %d bytes; want more than 64 MiB", info.Size())
	}

	whole := recordsProfile("")
	whole.Fields = ProfileFields{Text: []string{"row[].task"}}
	if err := mappedRowsError(mappedFixturePlan(t, path, whole)); err == nil || !strings.Contains(err.Error(), "not bounded") {
		t.Fatalf("whole-object mapping error = %v", err)
	}

	runtime.GC()
	var stats runtime.MemStats
	runtime.ReadMemStats(&stats)
	baseline := stats.HeapInuse
	peak := baseline
	count := 0
	plan := mappedFixturePlan(t, path, recordsProfile("row"))
	if err := StreamCanonicalTextBatches(context.Background(), plan, func(batch TextBatch) error {
		for _, row := range batch.Rows {
			if !bytes.HasPrefix([]byte(row.Text), []byte("task ")) {
				return fmt.Errorf("unexpected row text %.20q", row.Text)
			}
		}
		count += len(batch.Rows)
		runtime.ReadMemStats(&stats)
		peak = max(peak, stats.HeapInuse)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if count != rows {
		t.Fatalf("rows = %d, want %d", count, rows)
	}
	streamHeap := peak - baseline
	t.Logf("streamed %d rows from %d MiB with %d MiB incremental peak heap in use", count, info.Size()>>20, streamHeap>>20)
	// Batches hold up to AdapterBatchBytes (16 MiB) of text; the file is 80 MiB.
	if streamHeap > 64<<20 {
		t.Fatalf("incremental peak heap in use = %d MiB; want at most 64 MiB", streamHeap>>20)
	}
}
