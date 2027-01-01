// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/config"
)

func TestIndexIngestLaTeXProject(t *testing.T) {
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	local := (&url.URL{Scheme: "file", Path: filepath.ToSlash(t.TempDir())}).String()
	if err := config.Save(config.Config{
		Index: emptyCLIIndex(t),
		Lookaside: config.Lookaside{
			Publish: &config.Publish{URL: local, Workers: 1},
			Cache:   t.TempDir(),
			Scratch: t.TempDir(),
		},
		Ingest: config.Ingest{Staging: t.TempDir()},
	}); err != nil {
		t.Fatal(err)
	}

	handoff := t.TempDir()
	const chapter = "A sum: $a+b$."
	writeCLIFile(t, filepath.Join(handoff, "notes", "proof.tex"), chapter)
	writeBook := func(target string) {
		t.Helper()
		book := "\\begin{document}\n\\section{Proof}\n\\input{" + target + "}\n\\end{document}"
		writeCLIFile(t, filepath.Join(handoff, "notes", "book.tex"), book)
		// writeCLIFile appends one newline to each file.
		inventory := fmt.Sprintf("%x\t%d\tnotes/book.tex\n%x\t%d\tnotes/proof.tex\n",
			sha256.Sum256([]byte(book+"\n")), len(book)+1, sha256.Sum256([]byte(chapter+"\n")), len(chapter)+1)
		writeCLIFile(t, filepath.Join(handoff, "manifest.json"), fmt.Sprintf(`{
  "kind":"waldo-corpus-directory","schema":1,
  "corpus":{"id":"notes","title":"Notes","description":"Lecture notes."},
  "source":{"id":"notes","license":"CC-BY-4.0","input":{"format":"text"},
    "source":{"name":"Example","url":"https://example.test/notes","category":"public-dataset",
      "content":{"languages":["en"]},"license_evidence":{"declaration":"CC BY 4.0"}}},
  "raw":{"file_count":2,"byte_count":%d,"tree_sha256":"%x"}
}`, len(book)+len(chapter)+2, sha256.Sum256([]byte(inventory))))
	}

	writeBook("proof")
	output := filepath.Join(t.TempDir(), "export")
	for _, command := range [][]string{
		{"index", "ingest", handoff, "core/notes"},
		{"index", "verify", "core/notes", "--objects"},
		{"index", "export", "core/notes", output, "--format", "jsonl"},
		// Recheck the same manifest against the complete raw tree after conversion.
		{"index", "ingest", handoff, "core/replay", "--dry-run"},
	} {
		var stderr bytes.Buffer
		if code := Run(command, io.Discard, &stderr); code != 0 {
			t.Fatalf("%v: exit %d: %s", command, code, &stderr)
		}
	}
	paths, err := filepath.Glob(filepath.Join(output, "data", "core", "notes", "*.jsonl"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("JSONL files %v, error %v", paths, err)
	}
	data, err := os.ReadFile(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	var row struct {
		Text, License string
		SourceName    string `json:"source_name"`
		Meta          struct {
			Root  string
			Files int
		}
	}
	// Unmarshal rejects a second top-level object if the chapter was emitted separately.
	if err := json.Unmarshal(data, &row); err != nil {
		t.Fatal(err)
	}
	if row.Text != "Proof\n\n"+chapter+"\n" || row.License != "CC-BY-4.0" ||
		row.SourceName != "Example" || row.Meta.Root != "notes/book.tex" || row.Meta.Files != 2 {
		t.Fatalf("exported project = %+v", row)
	}

	writeCLIFile(t, filepath.Join(handoff, "notes", "proof.tex"), "A sum: $a-b$.")
	var stderr bytes.Buffer
	if code := Run([]string{"index", "ingest", handoff, "core/stale", "--dry-run"}, io.Discard, &stderr); code == 0 || !strings.Contains(stderr.String(), "raw tree does not match") {
		t.Fatalf("changed raw tree: exit %d: %s", code, &stderr)
	}
	writeCLIFile(t, filepath.Join(handoff, "notes", "proof.tex"), chapter)
	writeBook("missing")
	stderr.Reset()
	code := Run([]string{"index", "ingest", handoff, "core/broken", "--dry-run"}, io.Discard, &stderr)
	if code == 0 || !strings.Contains(stderr.String(), "missing dependency") || !strings.Contains(stderr.String(), "notes/missing.tex") {
		t.Fatalf("missing dependency: exit %d: %s", code, &stderr)
	}
}
