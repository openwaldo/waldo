// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/openwaldo/waldo/internal/training"
)

type externalRelease struct {
	Kind       string             `json:"kind"`
	Schema     int                `json:"schema"`
	Subject    string             `json:"subject"`
	Format     string             `json:"format"`
	ModelID    string             `json:"model_id"`
	Name       string             `json:"name"`
	SourceType string             `json:"source_type"`
	SourceID   string             `json:"source_id"`
	SourceBOM  string             `json:"source_bom_sha256"`
	RunID      string             `json:"run_id"`
	Artifacts  []ModelBOMArtifact `json:"artifacts"`
}

func isExternalPackage(directory string) bool {
	var h struct {
		Kind string `json:"kind"`
	}
	return readJSON(filepath.Join(directory, "MODEL.json"), &h) == nil && h.Kind == ExternalModelKind
}

// importExternalDirectory retains the immutable plan and full native run
// records. Import never normalizes opaque tensors or authorizes base.source.
func (puller Puller) importExternalDirectory(name, directory string) (Inspection, error) {
	if err := os.MkdirAll(puller.Root, 0755); err != nil {
		return Inspection{}, err
	}
	temporary, err := os.MkdirTemp(puller.Root, ".waldo-external-import-*")
	if err != nil {
		return Inspection{}, err
	}
	defer os.RemoveAll(temporary)
	staging := filepath.Join(temporary, "verified")
	var release externalRelease
	if err := readJSON(filepath.Join(directory, "BOM.json"), &release); err != nil {
		return Inspection{}, err
	}
	if release.Subject == "model-release" {
		if release.Kind != "openwaldo-bom" || release.Schema != 1 || release.Format != "huggingface" {
			return Inspection{}, fmt.Errorf("unsupported external release")
		}
		seen := map[string]bool{}
		for _, a := range release.Artifacts {
			if !safeExternalPath(a.Path) || seen[a.Path] {
				return Inspection{}, fmt.Errorf("invalid or duplicate external release path %q", a.Path)
			}
			seen[a.Path] = true
			source := filepath.Join(directory, filepath.FromSlash(a.Path))
			if err := regularExternalPath(directory, a.Path); err != nil {
				return Inspection{}, err
			}
			if err := VerifyArtifactFile(source, training.Artifact{Path: a.Path, SHA256: a.SHA256, Bytes: a.Bytes}); err != nil {
				return Inspection{}, err
			}
			if err := copyExternalFile(source, filepath.Join(staging, filepath.FromSlash(a.Path))); err != nil {
				return Inspection{}, err
			}
		}
		for _, required := range []string{"MODEL.json", "PLAN.json", "MODEL-BOM.json", lineageFile, ClosureFile, "config.json", "tokenizer.json", "model.safetensors"} {
			if !seen[required] {
				return Inspection{}, fmt.Errorf("external release is missing %s", required)
			}
		}
		var bom ModelBOM
		if err := readJSON(filepath.Join(staging, "MODEL-BOM.json"), &bom); err != nil {
			return Inspection{}, err
		}
		digest, err := hashJSON(bom)
		if err != nil || digest != release.SourceBOM || bom.ModelID != release.ModelID || bom.CurrentRunID != release.RunID || release.SourceType != "run" || release.SourceID != release.RunID || release.Name != bom.Name {
			return Inspection{}, fmt.Errorf("external release source identity mismatch")
		}
		found := false
		for _, run := range bom.Runs {
			if run.ID == release.RunID {
				found = true
				for _, a := range run.Artifacts {
					if !safeExternalPath(a.Path) {
						return Inspection{}, fmt.Errorf("invalid external run artifact path")
					}
					source := filepath.Join(staging, filepath.Base(a.Path))
					if err := VerifyArtifactFile(source, training.Artifact{Path: a.Path, SHA256: a.SHA256, Bytes: a.Bytes}); err != nil {
						return Inspection{}, err
					}
					if err := copyExternalFile(source, filepath.Join(staging, filepath.FromSlash(a.Path))); err != nil {
						return Inspection{}, err
					}
				}
			}
		}
		if !found {
			return Inspection{}, fmt.Errorf("external release current run missing")
		}
	} else {
		// Native packages already use managed relative paths. Copy only the
		// inspected publication, never arbitrary directory contents.
		inspection, err := Inspect("", directory)
		if err != nil {
			return Inspection{}, err
		}
		if _, err := CopyExternalPublication(inspection, staging); err != nil {
			return Inspection{}, err
		}
	}
	inspection, err := Inspect("", staging)
	if err != nil {
		return Inspection{}, err
	}
	// Needed: a release stages its own MODEL.json, which may be native.
	if inspection.Model.Kind != ExternalModelKind {
		return Inspection{}, fmt.Errorf("external package requires external model records")
	}
	if err := verifyModelArtifacts(inspection); err != nil {
		return Inspection{}, err
	}
	if release.Subject == "model-release" {
		// Needed: only release imports reach here; directory imports do not
		// otherwise check the output profile.
		if inspection.Plan.Output != "huggingface" {
			return Inspection{}, fmt.Errorf("external release requires huggingface output profile")
		}
		if err := CheckHistory(inspection); err != nil {
			return Inspection{}, err
		}
		for _, a := range release.Artifacts {
			if a.Role == ProvenanceRole {
				match := provenanceFile.FindStringSubmatch(a.Path)
				if match == nil {
					return Inspection{}, fmt.Errorf("invalid provenance name")
				}
				raw, err := os.ReadFile(filepath.Join(staging, a.Path))
				if err != nil {
					return Inspection{}, err
				}
				if _, err := decodePinnedRunBOM(raw, match[1]); err != nil {
					return Inspection{}, err
				}
			}
		}
	}
	publication := filepath.Join(temporary, "publication")
	if _, err := CopyExternalPublication(inspection, publication); err != nil {
		return Inspection{}, err
	}
	if release.Subject == "model-release" {
		for _, name := range []string{"EU-BOM.json", "ATTRIBUTION.md"} {
			if err := copyExternalFile(filepath.Join(staging, name), filepath.Join(publication, name)); err != nil {
				return Inspection{}, err
			}
		}
	}
	if _, err := Inspect("", publication); err != nil {
		return Inspection{}, err
	}
	destination := filepath.Join(puller.Root, name)
	if _, err := os.Stat(destination); !os.IsNotExist(err) {
		return Inspection{}, fmt.Errorf("model %q already exists", name)
	}
	if err := os.Rename(publication, destination); err != nil {
		return Inspection{}, err
	}
	return Inspect(puller.Root, name)
}

func safeExternalPath(name string) bool {
	return name != "" && !strings.Contains(name, "\\") && !filepath.IsAbs(name) && filepath.ToSlash(filepath.Clean(name)) == name && name != "." && name != ".." && !strings.HasPrefix(name, "../")
}
func regularExternalPath(root, name string) error {
	if !safeExternalPath(name) {
		return fmt.Errorf("invalid external path %q", name)
	}
	current := root
	for _, part := range strings.Split(name, "/") {
		current = filepath.Join(current, part)
		info, err := os.Lstat(current)
		if err != nil {
			return err
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("external publication refuses symbolic link %s", name)
		}
	}
	return nil
}
