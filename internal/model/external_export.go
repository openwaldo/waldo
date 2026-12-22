// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/openwaldo/waldo/internal/model/trainerapp"
	"github.com/openwaldo/waldo/internal/training"
)

// ExternalPublishedArtifacts revalidates the persisted publication allowlist,
// hashes, tensor values and JSON hooks without invoking the trainer.
func ExternalPublishedArtifacts(inspection Inspection, index int) ([]training.Artifact, error) {
	run := inspection.Runs[index]
	if run.Observation == nil {
		return nil, nil
	}
	directory := filepath.Join(inspection.Path, "runs", runDirectoryName(inspection.Model.Runs[index]), "artifacts")
	var published []trainerapp.Artifact
	for _, a := range run.Observation.Artifacts {
		name := strings.TrimPrefix(a.Path, "artifacts/")
		if name == a.Path || filepath.Base(name) != name {
			return nil, fmt.Errorf("invalid external published path %q", a.Path)
		}
		role, format := "configuration", "json"
		if name == "model.safetensors" {
			role, format = "weights", "safetensors"
		} else if !strings.HasSuffix(name, ".json") {
			return nil, fmt.Errorf("external publication requires Safetensors weights or JSON assets: %s", name)
		}
		a.Path = name
		published = append(published, trainerapp.Artifact{Artifact: a, Role: role, Format: format})
	}
	if err := trainerapp.VerifyPublished(directory, published); err != nil {
		return nil, err
	}
	return run.Observation.Artifacts, nil
}

// CopyExternalPublication copies only native lifecycle metadata and verified
// public artifacts. Recovery bundles, trainer HOME and caches are never copied.
// Returned paths form the complete allowlist for a release inventory.
func CopyExternalPublication(inspection Inspection, destination string) (map[string]string, error) {
	if inspection.Model.Kind != ExternalModelKind {
		return nil, fmt.Errorf("external model required")
	}
	if err := CheckHistory(inspection); err != nil {
		return nil, err
	}
	roles := map[string]string{}
	copyFile := func(name, role string) error {
		if err := regularExternalPath(inspection.Path, name); err != nil {
			return err
		}
		if err := copyExternalFile(filepath.Join(inspection.Path, filepath.FromSlash(name)), filepath.Join(destination, filepath.FromSlash(name))); err != nil {
			return err
		}
		roles[name] = role
		return nil
	}
	for _, name := range []string{"MODEL.json", "PLAN.json"} {
		if err := copyFile(name, "model-metadata"); err != nil {
			return nil, err
		}
	}
	if err := writeJSONAtomic(filepath.Join(destination, "MODEL-BOM.json"), inspection.BOM); err != nil {
		return nil, err
	}
	roles["MODEL-BOM.json"] = "model-metadata"
	if inspection.Model.Parent != nil {
		if err := copyFile(inspection.Model.Parent.Artifact.Path, "weights"); err != nil {
			return nil, err
		}
	}
	for i, pin := range inspection.Model.Runs {
		prefix := "runs/" + runDirectoryName(pin) + "/"
		for _, name := range []string{"RUN.json", "RUN-BOM.json"} {
			if err := copyFile(prefix+name, "model-metadata"); err != nil {
				return nil, err
			}
		}
		if inspection.RunBOMs[i].Preflight != nil {
			if err := copyFile(prefix+"PREFLIGHT.json", "model-metadata"); err != nil {
				return nil, err
			}
		}
		artifacts, err := ExternalPublishedArtifacts(inspection, i)
		if err != nil {
			return nil, err
		}
		for _, a := range artifacts {
			if err := copyFile(prefix+a.Path, artifactRole(a.Path)); err != nil {
				return nil, err
			}
		}
	}
	if _, err := os.Stat(filepath.Join(inspection.Path, lineageFile)); err == nil {
		if err := copyFile(lineageFile, "lineage"); err != nil {
			return nil, err
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	records, err := ProvenanceRecords(inspection)
	if err != nil {
		return nil, err
	}
	for digest, source := range records {
		name := "provenance-" + digest + ".json"
		if err := copyExternalFile(source, filepath.Join(destination, name)); err != nil {
			return nil, err
		}
		roles[name] = ProvenanceRole
	}
	closure, err := ModelClosure(inspection)
	if err != nil {
		return nil, err
	}
	if err := writeJSONAtomic(filepath.Join(destination, ClosureFile), closure); err != nil {
		return nil, err
	}
	roles[ClosureFile] = ClosureRole
	copied, err := Inspect("", destination)
	if err != nil {
		return nil, err
	}
	if copied.Model.ID != inspection.Model.ID {
		return nil, fmt.Errorf("external source identity changed during publication")
	}
	if err := verifyModelArtifacts(copied); err != nil {
		return nil, err
	}
	return roles, nil
}

func copyExternalFile(source, destination string) error {
	if err := os.MkdirAll(filepath.Dir(destination), 0755); err != nil {
		return err
	}
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	info, err := input.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("external publication requires regular files")
	}
	output, err := os.OpenFile(destination, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	_, err = io.Copy(output, input)
	closeErr := output.Close()
	if err != nil {
		return err
	}
	return closeErr
}
