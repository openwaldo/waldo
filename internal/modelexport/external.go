// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package modelexport

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/openwaldo/waldo/internal/model"
)

func exportExternalPackage(inspection model.Inspection, destination string, options Options) (string, error) {
	// Defense in depth: the CLI checks this first for a better error order, but
	// this package is also a library entry point.
	if inspection.Plan.Output != "huggingface" {
		return "", fmt.Errorf("huggingface export requires external trainer output: huggingface; use --format waldo for output: safetensors")
	}
	selected := inspection.BOM.CurrentRunID
	if selected == "" {
		return "", fmt.Errorf("external model has no current complete run")
	}
	absolute, err := filepath.Abs(destination)
	if err != nil {
		return "", err
	}
	if withinPath(inspection.Path, absolute) {
		return "", fmt.Errorf("model export destination must not be inside the source model")
	}
	absolute, temporary, cleanup, err := beginExport(destination)
	if err != nil {
		return "", err
	}
	committed := false
	defer func() { cleanup(committed) }()
	roles, err := model.CopyExternalPublication(inspection, temporary)
	if err != nil {
		return "", err
	}
	// Move the selected run's files to the standard Hugging Face root. Native
	// paths remain recorded in MODEL-BOM.json, so import restores them exactly.
	found, config, tokenizer := false, false, false
	for _, run := range inspection.BOM.Runs {
		if run.ID != selected {
			continue
		}
		// No state check: Inspect rebuilds the model BOM from the records and
		// refuses a mismatch, and only a complete, non-simulated run with weights
		// can be CurrentRunID (TestModelBOMCurrentRunRequiresCompleteWeights).
		found = true
		for _, a := range run.Artifacts {
			name := filepath.Base(a.Path)
			if _, exists := roles[name]; exists {
				return "", fmt.Errorf("external artifact conflicts with WALDO metadata: %s", name)
			}
			// The published-artifact allowlist admits any *.json name, so names
			// this export writes itself must be refused here.
			switch name {
			case "BOM.json", "EU-BOM.json", "TRAINING-CLOSURE.json", "LINEAGE.json":
				return "", fmt.Errorf("reserved external artifact %s", name)
			}
			if strings.HasPrefix(name, "provenance-") {
				return "", fmt.Errorf("reserved external artifact %s", name)
			}
			if err := os.Rename(filepath.Join(temporary, a.Path), filepath.Join(temporary, name)); err != nil {
				return "", err
			}
			roles[name] = roles[a.Path]
			delete(roles, a.Path)
			config = config || name == "config.json"
			tokenizer = tokenizer || name == "tokenizer.json"
		}
	}
	if !found || !config || !tokenizer {
		return "", fmt.Errorf("external huggingface output requires current weights, config.json and tokenizer.json")
	}
	for name, data := range map[string][]byte{"EU-BOM.json": options.EUBOM, "ATTRIBUTION.md": options.Attribution} {
		if len(data) == 0 {
			return "", fmt.Errorf("model export file %s is empty", name)
		}
		if err := os.WriteFile(filepath.Join(temporary, name), data, 0644); err != nil {
			return "", err
		}
	}
	roles["EU-BOM.json"] = "regulatory-disclosure"
	roles["ATTRIBUTION.md"] = "training-data-attribution"
	if len(options.Lineage) == 0 {
		options.Lineage, err = model.ReleaseLineage(filepath.Dir(inspection.Path), inspection, nil)
		if err != nil {
			return "", err
		}
	}
	if err := writeLineage(temporary, options.Lineage, roles); err != nil {
		return "", err
	}
	if err := writeProvenance(temporary, inspection, roles); err != nil {
		return "", err
	}
	inventory, err := inventoryFiles(temporary, roles)
	if err != nil {
		return "", err
	}
	sourceBOM, err := hashJSON(inspection.BOM)
	if err != nil {
		return "", err
	}
	bom := releaseBOM{Kind: "openwaldo-bom", Schema: 1, Subject: "model-release", Format: "huggingface", ModelID: inspection.Model.ID, Name: inspection.Model.Name, Interaction: inspection.EffectiveInteraction(), SourceType: "run", SourceID: selected, RunID: selected, SourceBOM: sourceBOM, Artifacts: inventory, Generated: inspection.Model.Updated}
	if err := writeJSON(filepath.Join(temporary, "BOM.json"), bom); err != nil {
		return "", err
	}
	if options.Finalize != nil {
		if err := options.Finalize(temporary); err != nil {
			return "", err
		}
	}
	if err := os.Rename(temporary, absolute); err != nil {
		return "", err
	}
	committed = true
	return absolute, nil
}
