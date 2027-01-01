// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package ingest

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLaTeXProjectIdentityAndReplay(t *testing.T) {
	root := t.TempDir()
	chapter := filepath.Join(root, "chapter.tex")
	book := filepath.Join(root, "main.tex")
	writeProbeFile(t, book, strings.Repeat("% a complete-file root may start beyond the probe window\n", 1600)+"\\begin{document}\n\\input{chapter}\n\\end{document}\n")
	writeProbeFile(t, chapter, "A short proof.")
	req := PlanRequest{Destination: "core/book", Title: "Book", Sources: []PlanSourceRequest{{
		ID: "notes", License: "CC-BY-4.0", InputRoot: root,
		Source:  PlanSource{Name: "Lecture notes", URL: "https://example.org/notes", Category: "public-dataset"},
		Profile: InputProfile{Format: "text"},
	}}}
	makePlan := func() Plan {
		t.Helper()
		probe, err := ProbePaths(t.Context(), []string{root})
		if err != nil {
			t.Fatal(err)
		}
		plan, err := NewPlanContext(t.Context(), probe, req)
		if err != nil {
			t.Fatal(err)
		}
		return plan
	}
	plan := makePlan()
	if len(plan.Inputs) != 2 || plan.Inputs[0].ProjectRoot != "main.tex" || plan.Inputs[1].ProjectRoot != "main.tex" {
		t.Fatalf("project inputs %#v", plan.Inputs)
	}
	rows := 0
	var source string
	collect := func(batch TextBatch) error {
		for _, row := range batch.Rows {
			rows++
			if row.License != "CC-BY-4.0" || row.SourceName == nil || *row.SourceName != "Lecture notes" || !row.MainContent {
				t.Fatalf("source metadata %#v", row)
			}
			source = row.Source
		}
		return nil
	}
	if err := StreamCanonicalTextBatches(t.Context(), plan, collect); err != nil || rows != 1 {
		t.Fatalf("initial stream rows=%d err=%v", rows, err)
	}
	firstSource := source
	firstID, err := plan.Identity()
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(plan)
	if err != nil {
		t.Fatal(err)
	}
	var replay Plan
	if err := json.Unmarshal(data, &replay); err != nil {
		t.Fatal(err)
	}
	if id, err := replay.Identity(); err != nil || id != firstID {
		t.Fatalf("persisted plan changed: %v", err)
	}
	replay.Inputs[0].ProjectRoot = "absent.tex"
	if err := replay.Validate(); err == nil {
		t.Fatal("accepted dependency without a planned root")
	}
	sameID, err := makePlan().Identity()
	if err != nil || firstID != sameID {
		t.Fatalf("plan identity not stable: %v", err)
	}
	// Same length. Checking just the byte count would miss this replacement.
	if err := os.WriteFile(chapter, []byte("A short lemma."), 0600); err != nil {
		t.Fatal(err)
	}
	if err := StreamCanonicalTextBatches(t.Context(), plan, collect); err == nil || !strings.Contains(err.Error(), "changed") || rows != 1 {
		t.Fatalf("stale stream rows=%d err=%v", rows, err)
	}
	revised := makePlan()
	nextID, err := revised.Identity()
	if err != nil || firstID == nextID {
		t.Fatalf("plan did not pin changed document: %v", err)
	}
	if err := StreamCanonicalTextBatches(t.Context(), revised, collect); err != nil || rows != 2 || source == firstSource {
		t.Fatalf("revision rows=%d source=%s err=%v", rows, source, err)
	}
}

func TestLaTeXProfileKeepsAdapterIdentityAlongsideMapping(t *testing.T) {
	plan := Plan{Inputs: []PlanInput{
		{Adapter: LaTeXTextAdapter, Profile: InputProfile{Format: "text"}},
		{Adapter: "jsonl", Profile: InputProfile{Format: "jsonl", Type: ProfileRecordMap}},
	}}
	before := conversionProfile(plan)
	if !strings.HasPrefix(before, "canonical-document-text-v1@sha256:") {
		t.Fatalf("mixed document profile = %s", before)
	}
	plan.Inputs[1].Adapter = "different-converter"
	if before == conversionProfile(plan) {
		t.Fatal("mixed profile dropped adapter identities")
	}
}

func TestLaTeXDiscoveryInTextSource(t *testing.T) {
	root := t.TempDir()
	writeProbeFile(t, filepath.Join(root, "notes.txt"), "Unrelated text.")
	writeProbeFile(t, filepath.Join(root, "raw/books/one/main.tex"), `\begin{document}Answer: \input{parts/n}\end{document}`)
	writeProbeFile(t, filepath.Join(root, "raw/books/one/parts/n.tex"), "42")
	writeProbeFile(t, filepath.Join(root, "elsewhere/two.tex"), `\begin{document}Second.\end{document}`)
	req := PlanRequest{Destination: "core/books", Title: "Books", Sources: []PlanSourceRequest{{
		ID: "notes", License: "CC-BY-4.0", InputRoot: root,
		Source:  PlanSource{Name: "Lecture notes", URL: "https://example.org/notes", Category: "public-dataset"},
		Profile: InputProfile{Format: "text"},
	}}}
	probe, err := ProbePaths(t.Context(), []string{root})
	if err != nil {
		t.Fatal(err)
	}
	plan, err := NewPlanContext(t.Context(), probe, req)
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	if err := StreamCanonicalTextBatches(t.Context(), plan, func(batch TextBatch) error {
		for _, row := range batch.Rows {
			texts = append(texts, strings.TrimSpace(row.Text))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(texts, "|"); got != "Second.|Unrelated text.|Answer: 42" {
		t.Fatalf("documents = %q", got)
	}
	req.Sources[0].Profile.Format = "latex"
	if _, err := NewPlanContext(t.Context(), probe, req); err == nil {
		t.Fatal("accepted a LaTeX-specific manifest selector")
	}
}
