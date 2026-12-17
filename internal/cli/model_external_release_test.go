// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/modelexport"
)

func trainedExternalFixture(t *testing.T, profile string) (string, model.Inspection) {
	t.Helper()
	compose, root := externalCLIFixture(t, profile)
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
		t.Fatalf("train: %s", stderr.String())
	}
	inspection, err := model.Inspect(root, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	return root, inspection
}

func releaseOptions() modelexport.Options {
	return modelexport.Options{EUBOM: []byte(`{}`), Attribution: []byte("attribution")}
}

// Every refused format must stop on the external-model check itself, not on a
// later architecture or tensor-conversion error.
func TestExternalExportRefusalsNameTheOutputProfile(t *testing.T) {
	root, inspection := trainedExternalFixture(t, "safetensors")
	_, err := modelexport.ExportHuggingFace(context.Background(), inspection, filepath.Join(t.TempDir(), "hf"), releaseOptions())
	if err == nil || !strings.Contains(err.Error(), "requires external trainer output: huggingface") {
		t.Fatalf("safetensors output exported as huggingface: %v", err)
	}
	if _, err := modelexport.ExportMLX(context.Background(), inspection, filepath.Join(t.TempDir(), "mlx"), releaseOptions()); err == nil || err.Error() != "mlx export does not support external models" {
		t.Fatalf("mlx: %v", err)
	}
	for name, export := range map[string]func(context.Context, model.Inspection, string, modelexport.Options) (string, error){"gguf": modelexport.ExportGGUF, "ollama": modelexport.ExportOllama} {
		destination := filepath.Join(t.TempDir(), name)
		if _, err := export(context.Background(), inspection, destination, releaseOptions()); err == nil || err.Error() != "gguf/ollama export does not support external models" {
			t.Fatalf("%s: %v", name, err)
		}
		if _, err := os.Stat(destination); !os.IsNotExist(err) {
			t.Fatalf("%s refusal left a destination", name)
		}
	}
	_ = root
	for _, format := range []string{"mlx", "gguf", "ollama"} {
		var stdout, stderr bytes.Buffer
		if code := Run([]string{"model", "export", "fixture", filepath.Join(t.TempDir(), "out"), "--format", format, "--allow-incomplete"}, &stdout, &stderr); code == 0 || !strings.Contains(stderr.String(), format+" export does not support external models") {
			t.Fatalf("%s: %d %s", format, code, stderr.String())
		}
	}
}

func TestExternalHuggingFaceExportRefusals(t *testing.T) {
	root, trained := trainedExternalFixture(t, "huggingface")
	for _, missing := range []string{"config.json", "tokenizer.json"} {
		t.Run("bypass-completion-"+missing, func(t *testing.T) {
			// Rewrite a valid stored record to exercise the export defense independently
			// of completion. Keep observation pins consistent so the file guard is reached.
			directory := copyReleaseTree(t, trained.Path)
			inspection, err := model.Inspect("", directory)
			if err != nil {
				t.Fatal(err)
			}
			run := &inspection.BOM.Runs[0]
			for j, a := range run.Artifacts {
				if filepath.Base(a.Path) == missing {
					run.Artifacts = append(run.Artifacts[:j:j], run.Artifacts[j+1:]...)
					break
				}
			}
			observation := inspection.Runs[0].Observation
			for j, a := range observation.Artifacts {
				if filepath.Base(a.Path) == missing {
					observation.Artifacts = append(observation.Artifacts[:j:j], observation.Artifacts[j+1:]...)
					break
				}
			}
			raw, err := json.Marshal(observation)
			if err != nil {
				t.Fatal(err)
			}
			hash := sha256.Sum256(raw)
			pin := &inspection.Model.Runs[0]
			pin.Artifacts = observation.Artifacts
			pin.ObservationSHA256 = hex.EncodeToString(hash[:])
			run.ObservationSHA256 = pin.ObservationSHA256
			for name, value := range map[string]any{
				"MODEL.json": inspection.Model, "MODEL-BOM.json": inspection.BOM,
				filepath.Join(filepath.Dir(run.RunBOM), "RUN.json"): inspection.Runs[0],
			} {
				raw, err := json.Marshal(value)
				if err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(filepath.Join(directory, name), raw, 0600); err != nil {
					t.Fatal(err)
				}
			}
			inspection, err = model.Inspect("", directory)
			if err != nil {
				t.Fatal(err)
			}

			_, err = modelexport.ExportHuggingFace(context.Background(), inspection, filepath.Join(t.TempDir(), "release"), releaseOptions())
			if err == nil || !strings.Contains(err.Error(), "requires current weights, config.json and tokenizer.json") {
				t.Fatalf("export guard: %v", err)
			}
		})
	}

	for _, test := range []struct {
		name, want string
		change     func(*model.Inspection, *modelexport.Options) string
	}{
		{"no-current-run", "no current complete run", func(i *model.Inspection, _ *modelexport.Options) string { i.BOM.CurrentRunID = ""; return "" }},
		{"inside-source", "inside the source model", func(i *model.Inspection, _ *modelexport.Options) string { return filepath.Join(i.Path, "export") }},
		{"empty-eu-bom", "EU-BOM.json is empty", func(_ *model.Inspection, o *modelexport.Options) string { o.EUBOM = nil; return "" }},
		{"empty-attribution", "ATTRIBUTION.md is empty", func(_ *model.Inspection, o *modelexport.Options) string { o.Attribution = nil; return "" }},
	} {
		t.Run(test.name, func(t *testing.T) {
			inspection, err := model.Inspect(root, "fixture")
			if err != nil {
				t.Fatal(err)
			}
			options := releaseOptions()
			destination := test.change(&inspection, &options)
			if destination == "" {
				destination = filepath.Join(t.TempDir(), "release")
			}
			if _, err := modelexport.ExportHuggingFace(context.Background(), inspection, destination, options); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("want %q, got %v", test.want, err)
			}
			if _, err := os.Stat(destination); !os.IsNotExist(err) {
				t.Fatal("refused export left a destination")
			}
		})
	}
}

func TestExternalHuggingFaceCompletionRefusals(t *testing.T) {
	save := func(name, data, role string) string {
		return "save(begin['paths']['artifacts'], '" + name + "', b'" + data + "', '" + role + "', 'json')"
	}
	config := save("config.json", `{"model_type":"fixture-unknown-to-go"}`, "configuration")
	tokenizer := save("tokenizer.json", `{}`, "tokenizer")
	for _, test := range []struct{ name, published, want string }{
		{"missing-config", "artifact, " + tokenizer, "requires config.json and tokenizer.json"},
		{"missing-tokenizer", "artifact, " + config, "requires config.json and tokenizer.json"},
		// The loader files are named files, not roles: other JSON with the
		// same role does not stand in for them.
		{"config-role-under-another-name", "artifact, " + save("generation_config.json", `{"model_type":"fixture"}`, "configuration") + ", " + tokenizer, "requires config.json and tokenizer.json"},
		{"tokenizer-role-under-another-name", "artifact, " + config + ", " + save("tokenizer_config.json", `{}`, "tokenizer"), "requires config.json and tokenizer.json"},
		{"missing-model-type", "artifact, " + save("config.json", `{}`, "configuration") + ", " + tokenizer, "non-empty string model_type"},
		{"empty-model-type", "artifact, " + save("config.json", `{"model_type":""}`, "configuration") + ", " + tokenizer, "non-empty string model_type"},
		{"numeric-model-type", "artifact, " + save("config.json", `{"model_type":42}`, "configuration") + ", " + tokenizer, "non-empty string model_type"},
		{"remote-code", "artifact, " + save("config.json", `{"model_type":"fixture","nested":{"auto_map":{}}}`, "configuration") + ", " + tokenizer, "remote-code hook auto_map"},
	} {
		t.Run(test.name, func(t *testing.T) {
			compose, root := externalCLIFixture(t, "huggingface", test.published)
			var stdout, stderr bytes.Buffer
			if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code == 0 || !strings.Contains(stderr.String(), test.want) {
				t.Fatalf("want training refusal %q, got %d: %s", test.want, code, stderr.String())
			}
			inspection, err := model.Inspect(root, "fixture")
			if err != nil {
				t.Fatal(err)
			}
			if inspection.Model.Runs[0].State != model.RunFailed {
				t.Fatalf("run state: %s", inspection.Model.Runs[0].State)
			}
		})
	}
}

// A trainer may publish any JSON name, so the release layout must refuse names
// that would replace WALDO's own metadata or omit the promised loader files.
func TestExternalHuggingFaceExportRefusesTrainerPublishedLayout(t *testing.T) {
	save := func(name, role string) string {
		return "save(begin['paths']['artifacts'], '" + name + "', b'{}', '" + role + "', 'json')"
	}
	config, tokenizer := "save(begin['paths']['artifacts'], 'config.json', b'{\"model_type\":\"fixture-unknown-to-go\"}', 'configuration', 'json')", save("tokenizer.json", "tokenizer")
	for _, test := range []struct{ name, published, want string }{
		{"metadata-conflict", "artifact, " + config + ", " + tokenizer + ", " + save("PLAN.json", "configuration"), "conflicts with WALDO metadata: PLAN.json"},
		{"reserved-bom", "artifact, " + config + ", " + tokenizer + ", " + save("BOM.json", "configuration"), "reserved external artifact BOM.json"},
		{"reserved-eu-bom", "artifact, " + config + ", " + tokenizer + ", " + save("EU-BOM.json", "configuration"), "reserved external artifact EU-BOM.json"},
		{"reserved-lineage", "artifact, " + config + ", " + tokenizer + ", " + save("LINEAGE.json", "configuration"), "reserved external artifact LINEAGE.json"},
		{"reserved-closure", "artifact, " + config + ", " + tokenizer + ", " + save(model.ClosureFile, "configuration"), model.ClosureFile},
		{"reserved-provenance", "artifact, " + config + ", " + tokenizer + ", " + save("provenance-x.json", "configuration"), "reserved external artifact provenance-x.json"},
	} {
		t.Run(test.name, func(t *testing.T) {
			compose, root := externalCLIFixture(t, "huggingface", test.published)
			var stdout, stderr bytes.Buffer
			if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
				t.Fatalf("train: %s", stderr.String())
			}
			inspection, err := model.Inspect(root, "fixture")
			if err != nil {
				t.Fatal(err)
			}
			destination := filepath.Join(t.TempDir(), "release")
			if _, err := modelexport.ExportHuggingFace(context.Background(), inspection, destination, releaseOptions()); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("want %q, got %v", test.want, err)
			}
			if _, err := os.Stat(destination); !os.IsNotExist(err) {
				t.Fatal("refused export left a destination")
			}
		})
	}
}

type releaseInventory struct {
	raw       map[string]any
	artifacts []map[string]any
}

func readReleaseInventory(t *testing.T, directory string) releaseInventory {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(directory, "BOM.json"))
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]any
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatal(err)
	}
	var artifacts []map[string]any
	for _, a := range raw["artifacts"].([]any) {
		artifacts = append(artifacts, a.(map[string]any))
	}
	return releaseInventory{raw, artifacts}
}

func (r releaseInventory) write(t *testing.T, directory string) {
	t.Helper()
	list := make([]any, len(r.artifacts))
	for i, a := range r.artifacts {
		list[i] = a
	}
	r.raw["artifacts"] = list
	data, err := json.Marshal(r.raw)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(directory, "BOM.json"), data, 0644); err != nil {
		t.Fatal(err)
	}
}

func (r releaseInventory) find(name string) map[string]any {
	for _, a := range r.artifacts {
		if a["path"] == name {
			return a
		}
	}
	return nil
}

// rehash records new content for an inventory entry, as a careless or hostile
// release editor would, so only WALDO's semantic checks can refuse it.
func (r releaseInventory) rehash(t *testing.T, directory, name string, data []byte) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(directory, name), data, 0644); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	entry := r.find(name)
	if entry == nil {
		t.Fatalf("inventory has no %s", name)
	}
	entry["sha256"] = hex.EncodeToString(sum[:])
	entry["bytes"] = float64(len(data))
}

func copyReleaseTree(t *testing.T, source string) string {
	t.Helper()
	destination := filepath.Join(t.TempDir(), "release")
	err := filepath.WalkDir(source, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		relative, _ := filepath.Rel(source, path)
		target := filepath.Join(destination, relative)
		if d.IsDir() {
			return os.MkdirAll(target, 0755)
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return os.WriteFile(target, data, 0644)
	})
	if err != nil {
		t.Fatal(err)
	}
	return destination
}

func TestExternalHuggingFaceReleaseContentsAndImportRefusals(t *testing.T) {
	_, inspection := trainedExternalFixture(t, "huggingface")
	release := filepath.Join(t.TempDir(), "release")
	if _, err := modelexport.ExportHuggingFace(context.Background(), inspection, release, releaseOptions()); err != nil {
		t.Fatal(err)
	}
	inventory := readReleaseInventory(t, release)
	canonical, err := json.Marshal(inspection.BOM)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(canonical)
	if inventory.raw["source_bom_sha256"] != hex.EncodeToString(sum[:]) || inventory.raw["model_id"] != inspection.Model.ID || inventory.raw["run_id"] != inspection.BOM.CurrentRunID || inventory.raw["source_id"] != inspection.BOM.CurrentRunID || inventory.raw["format"] != "huggingface" || inventory.raw["subject"] != "model-release" {
		t.Fatalf("release envelope does not pin its source: %v", inventory.raw)
	}
	roles := map[string]string{
		"model.safetensors": "weights", "config.json": "configuration", "tokenizer.json": "tokenizer",
		"MODEL.json": "model-metadata", "PLAN.json": "model-metadata", "MODEL-BOM.json": "model-metadata",
		"LINEAGE.json": "lineage", model.ClosureFile: model.ClosureRole, "provenance-" + inspection.Model.Runs[0].BOMSHA256 + ".json": model.ProvenanceRole,
		"EU-BOM.json": "regulatory-disclosure", "ATTRIBUTION.md": "training-data-attribution",
	}
	for name, role := range roles {
		entry := inventory.find(name)
		if entry == nil || entry["role"] != role {
			t.Errorf("%s: want role %q, got %v", name, role, entry)
		}
	}
	for _, a := range inventory.artifacts {
		if path := a["path"].(string); strings.HasPrefix(path, "runs/") && strings.Contains(path, "/artifacts/") {
			t.Errorf("current public artifact %s was not moved to the release root", path)
		}
	}

	for _, test := range []struct {
		name   string
		change func(t *testing.T, directory string, r *releaseInventory)
	}{
		{"unsupported-format", func(t *testing.T, d string, r *releaseInventory) { r.raw["format"] = "waldo" }},
		{"unsupported-kind", func(t *testing.T, d string, r *releaseInventory) { r.raw["kind"] = "openwaldo-external-bom" }},
		{"parent-path", func(t *testing.T, d string, r *releaseInventory) {
			data := []byte(`{}`)
			if err := os.WriteFile(filepath.Join(d, "..", "outside.json"), data, 0644); err != nil {
				t.Fatal(err)
			}
			sum := sha256.Sum256(data)
			r.artifacts = append(r.artifacts, map[string]any{"role": "configuration", "path": "../outside.json", "sha256": hex.EncodeToString(sum[:]), "bytes": float64(len(data))})
		}},
		{"duplicate-path", func(t *testing.T, d string, r *releaseInventory) {
			r.artifacts = append(r.artifacts, r.find("config.json"))
		}},
		{"symlink", func(t *testing.T, d string, r *releaseInventory) {
			outside := filepath.Join(t.TempDir(), "tokenizer.json")
			data, _ := os.ReadFile(filepath.Join(d, "tokenizer.json"))
			if err := os.WriteFile(outside, data, 0644); err != nil {
				t.Fatal(err)
			}
			os.Remove(filepath.Join(d, "tokenizer.json"))
			if err := os.Symlink(outside, filepath.Join(d, "tokenizer.json")); err != nil {
				t.Fatal(err)
			}
		}},
		{"tampered-attribution", func(t *testing.T, d string, r *releaseInventory) {
			if err := os.WriteFile(filepath.Join(d, "ATTRIBUTION.md"), []byte("ATTRIBUTION"), 0644); err != nil {
				t.Fatal(err)
			}
		}},
		{"missing-lineage", func(t *testing.T, d string, r *releaseInventory) { dropReleaseFile(t, d, r, "LINEAGE.json") }},
		{"missing-closure", func(t *testing.T, d string, r *releaseInventory) { dropReleaseFile(t, d, r, model.ClosureFile) }},
		{"source-bom", func(t *testing.T, d string, r *releaseInventory) {
			r.raw["source_bom_sha256"] = strings.Repeat("0", 64)
		}},
		{"model-id", func(t *testing.T, d string, r *releaseInventory) { r.raw["model_id"] = strings.Repeat("0", 64) }},
		{"name", func(t *testing.T, d string, r *releaseInventory) { r.raw["name"] = "other" }},
		{"source-type", func(t *testing.T, d string, r *releaseInventory) { r.raw["source_type"] = "model" }},
		{"closure", func(t *testing.T, d string, r *releaseInventory) {
			var closure map[string]any
			data, _ := os.ReadFile(filepath.Join(d, model.ClosureFile))
			if err := json.Unmarshal(data, &closure); err != nil {
				t.Fatal(err)
			}
			closure["complete"] = !closure["complete"].(bool)
			data, _ = json.Marshal(closure)
			r.rehash(t, d, model.ClosureFile, data)
		}},
		{"provenance", func(t *testing.T, d string, r *releaseInventory) {
			name := "provenance-" + inspection.Model.Runs[0].BOMSHA256 + ".json"
			var bom map[string]any
			data, _ := os.ReadFile(filepath.Join(d, name))
			if err := json.Unmarshal(data, &bom); err != nil {
				t.Fatal(err)
			}
			bom["stage"] = "other"
			data, _ = json.Marshal(bom)
			r.rehash(t, d, name, data)
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			directory := copyReleaseTree(t, release)
			r := readReleaseInventory(t, directory)
			test.change(t, directory, &r)
			r.write(t, directory)
			models := filepath.Join(t.TempDir(), "models")
			if _, err := (model.Puller{Root: models}).PullDirectory("imported", directory, model.OriginSource{Provider: "fixture"}); err == nil {
				t.Fatal("tampered external release imported")
			}
			if _, err := os.Stat(filepath.Join(models, "imported")); !os.IsNotExist(err) {
				t.Fatal("refused import left a model")
			}
		})
	}

	directory := copyReleaseTree(t, release)
	imported, err := (model.Puller{Root: filepath.Join(t.TempDir(), "models")}).PullDirectory("imported", directory, model.OriginSource{Provider: "fixture"})
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"LINEAGE.json", model.ClosureFile, "EU-BOM.json", "ATTRIBUTION.md"} {
		if _, err := os.Stat(filepath.Join(imported.Path, name)); err != nil {
			t.Errorf("import dropped %s: %v", name, err)
		}
	}
	for _, a := range imported.Model.Runs[0].Artifacts {
		if _, err := os.Stat(filepath.Join(imported.Path, filepath.Dir(imported.BOM.Runs[0].RunBOM), filepath.FromSlash(a.Path))); err != nil {
			t.Errorf("import did not restore managed path %s: %v", a.Path, err)
		}
	}
}

func dropReleaseFile(t *testing.T, directory string, r *releaseInventory, name string) {
	t.Helper()
	if err := os.Remove(filepath.Join(directory, name)); err != nil {
		t.Fatal(err)
	}
	var kept []map[string]any
	for _, a := range r.artifacts {
		if a["path"] != name {
			kept = append(kept, a)
		}
	}
	r.artifacts = kept
}

// importRelease pulls a release directory into a fresh root and returns the
// refusal, checking that a refused import leaves no model behind.
func importRelease(t *testing.T, directory string) error {
	t.Helper()
	models := filepath.Join(t.TempDir(), "models")
	_, err := (model.Puller{Root: models}).PullDirectory("imported", directory, model.OriginSource{Provider: "fixture"})
	if err != nil {
		if _, statErr := os.Stat(filepath.Join(models, "imported")); !os.IsNotExist(statErr) {
			t.Fatal("refused import left a model")
		}
	}
	return err
}

// A release names the run it publishes. Naming an earlier run of the same
// model, whose records the release carries, must be refused on the source
// identity rather than on whatever file check happens to fail next.
func TestExternalReleaseImportRefusesEarlierRun(t *testing.T) {
	compose, root := externalCLIFixture(t, "huggingface")
	raw, err := os.ReadFile(compose)
	if err != nil {
		t.Fatal(err)
	}
	stages := strings.SplitN(string(raw), "stages:\n", 2)
	if len(stages) != 2 {
		t.Fatal("fixture compose layout changed")
	}
	second := strings.Replace(stages[1], "name: pretrain", "name: second", 1)
	if err = os.WriteFile(compose, []byte(string(raw)+second), 0644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
		t.Fatalf("train: %s", stderr.String())
	}
	inspection, err := model.Inspect(root, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if len(inspection.BOM.Runs) != 2 || inspection.BOM.CurrentRunID != inspection.BOM.Runs[1].ID {
		t.Fatalf("two-stage fixture runs: %+v current %s", inspection.BOM.Runs, inspection.BOM.CurrentRunID)
	}
	earlier := inspection.BOM.Runs[0].ID
	release := filepath.Join(t.TempDir(), "release")
	if _, err = modelexport.ExportHuggingFace(context.Background(), inspection, release, releaseOptions()); err != nil {
		t.Fatal(err)
	}
	if err = importRelease(t, copyReleaseTree(t, release)); err != nil {
		t.Fatalf("untampered two-run release: %v", err)
	}
	directory := copyReleaseTree(t, release)
	r := readReleaseInventory(t, directory)
	r.raw["run_id"], r.raw["source_id"] = earlier, earlier
	r.write(t, directory)
	if err = importRelease(t, directory); err == nil || err.Error() != "external release source identity mismatch" {
		t.Fatalf("release naming an earlier run: %v", err)
	}
}

// A Hugging Face release of a model whose trainer declared safetensors output
// can only be made by hand; import must refuse it on the output profile.
func TestExternalReleaseImportRefusesSafetensorsProfile(t *testing.T) {
	published := "artifact, save(begin['paths']['artifacts'], 'config.json', b'{\"model_type\":\"qwen3\"}', 'configuration', 'json'), save(begin['paths']['artifacts'], 'tokenizer.json', b'{}', 'tokenizer', 'json')"
	compose, root := externalCLIFixture(t, "safetensors", published)
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
		t.Fatalf("train: %s", stderr.String())
	}
	inspection, err := model.Inspect(root, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if inspection.Plan.Output != "safetensors" {
		t.Fatalf("fixture output profile = %q", inspection.Plan.Output)
	}
	// Bypass only the exporter's own profile check; every file in the release
	// is the model's real, hash-pinned record.
	forged := inspection
	forged.Plan.Output = "huggingface"
	release := filepath.Join(t.TempDir(), "release")
	if _, err = modelexport.ExportHuggingFace(context.Background(), forged, release, releaseOptions()); err != nil {
		t.Fatal(err)
	}
	if err = importRelease(t, release); err == nil || err.Error() != "external release requires huggingface output profile" {
		t.Fatalf("hand-made release of a safetensors model: %v", err)
	}
}
