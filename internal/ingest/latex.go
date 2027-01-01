// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package ingest

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/openwaldo/waldo/internal/ingest/latex"
	"github.com/openwaldo/waldo/internal/shard"
)

const LaTeXTextAdapter = "latex-text-v1"

type latexKey struct{ source, root string }

// Keep raw artifacts in plan order for progress and acquisition identity.
// Each file names its unique logical root within the manifest source.
func (plan Plan) bindLaTeX(ctx context.Context) error {
	bySource := make(map[string][]*PlanInput)
	for i, in := range plan.Inputs {
		if in.Adapter == LaTeXTextAdapter {
			bySource[in.SourceID] = append(bySource[in.SourceID], &plan.Inputs[i])
		}
	}
	for _, src := range plan.Sources {
		members := bySource[src.ID]
		if len(members) == 0 {
			continue
		}
		projects, err := readLaTeX(ctx, members)
		if err != nil {
			return fmt.Errorf("LaTeX source %s: %w", src.ID, err)
		}
		roots := make(map[string]string)
		for _, p := range projects {
			// A dry run must reject unsupported markup before assembly.
			if _, err := p.Text(); err != nil {
				return fmt.Errorf("LaTeX source %s, root %s: %w", src.ID, p.Root, err)
			}
			for _, name := range p.Members {
				roots[name] = p.Root
			}
		}
		for _, in := range members {
			in.ProjectRoot = roots[in.SourcePath]
		}
	}
	return nil
}

func (plan Plan) latexGroups() (map[latexKey][]*PlanInput, error) {
	var groups map[latexKey][]*PlanInput
	var owners map[latexKey]string
	for i, in := range plan.Inputs {
		if in.Adapter != LaTeXTextAdapter {
			continue
		}
		if groups == nil {
			groups = make(map[latexKey][]*PlanInput)
			owners = make(map[latexKey]string)
		}
		file := latexKey{in.SourceID, in.SourcePath}
		if _, exists := owners[file]; exists {
			return nil, fmt.Errorf("duplicate LaTeX file %q", in.SourcePath)
		}
		owners[file] = in.ProjectRoot
		key := latexKey{in.SourceID, in.ProjectRoot}
		groups[key] = append(groups[key], &plan.Inputs[i])
	}
	for key := range groups {
		if owners[key] != key.root {
			return nil, fmt.Errorf("missing LaTeX root %q in source %s", key.root, key.source)
		}
	}
	return groups, nil
}

// Resolve includes against verified in-memory content only. Never open a
// path taken from a TeX command. Limit the entire source before reading it.
func readLaTeX(ctx context.Context, inputs []*PlanInput) ([]latex.Project, error) {
	const maxFiles = 4096
	const maxBytes = 16 << 20
	remaining := int64(maxBytes)
	if len(inputs) > maxFiles {
		return nil, fmt.Errorf("LaTeX source exceeds %d files", maxFiles)
	}
	for _, in := range inputs {
		if in.Artifact.Bytes <= 0 || in.Artifact.Bytes > remaining {
			return nil, fmt.Errorf("empty LaTeX file or source exceeds %d bytes at %s", maxBytes, in.SourcePath)
		}
		remaining -= in.Artifact.Bytes
	}
	files := make(map[string]string, len(inputs))
	for _, in := range inputs {
		if _, exists := files[in.SourcePath]; exists {
			return nil, fmt.Errorf("duplicate project file %s", in.SourcePath)
		}
		text, err := readTeXFile(ctx, in.Artifact)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", in.SourcePath, err)
		}
		files[in.SourcePath] = text
	}
	return latex.Plan(files)
}

func readTeXFile(ctx context.Context, a Artifact) (string, error) {
	info, err := os.Lstat(a.Path)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("expected regular LaTeX file")
	}
	file, err := os.Open(a.Path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	b, err := io.ReadAll(io.LimitReader(&contextReader{ctx: ctx, reader: file}, a.Bytes+1))
	if err != nil {
		return "", err
	}
	h := sha256.Sum256(b)
	if int64(len(b)) != a.Bytes || hex.EncodeToString(h[:]) != a.SHA256 {
		return "", fmt.Errorf("artifact changed after the ingestion plan was accepted")
	}
	text := string(b)
	return text, unchangedInput(file, info)
}

func streamLaTeX(ctx context.Context, plan Plan, root PlanInput, inputs []*PlanInput, emit func(TextBatch) error) error {
	projects, err := readLaTeX(ctx, inputs)
	if err != nil {
		return fmt.Errorf("LaTeX project %s: %w", root.SourcePath, err)
	}
	if len(projects) != 1 || projects[0].Root != root.SourcePath {
		return fmt.Errorf("LaTeX project %s differs from plan", root.SourcePath)
	}
	text, err := projects[0].Text()
	if err != nil {
		return fmt.Errorf("convert %s: %w", root.SourcePath, err)
	}
	text += "\n"
	if int64(len(text)) > plan.Writer.RecordMaximumBytes {
		return fmt.Errorf("LaTeX project %s exceeds record limit", root.SourcePath)
	}
	h := sha256.New()
	writeIdentityString(h, LaTeXTextAdapter)
	writeIdentityString(h, root.SourcePath)
	for _, in := range inputs {
		writeIdentityString(h, in.SourcePath)
		writeIdentityString(h, in.Artifact.SHA256)
	}
	data, err := json.Marshal(map[string]any{"format": "latex", "files": len(inputs), "root": root.SourcePath})
	if err != nil {
		return err
	}
	meta := string(data)
	row, err := profiledFileRow(plan, root, text, "sha256:"+hex.EncodeToString(h.Sum(nil)), "", "", "", &meta)
	if err != nil {
		return err
	}
	return emit(TextBatch{Rows: []shard.TextRow{row}, LogicalBytes: int64(len(text)), InputBytes: root.Artifact.Bytes})
}
