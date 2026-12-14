// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/modelexport"
)

func TestExternalExportRoundTrip(t *testing.T) {
	for _, profile := range []string{"safetensors", "huggingface"} {
		t.Run(profile, func(t *testing.T) {
			compose, root := externalCLIFixture(t, profile)
			provider := filepath.Join(t.TempDir(), "provider.json")
			writeCLIFile(t, provider, `{"kind":"waldo-disclosure-provider","schema":1,"provider":{"name":"Example","address":"1 Test Way","contact":"test@example.invalid"},"code_of_practice_status":"not-assessed","copyright_policy_url":"https://example.invalid/copyright"}`)
			configuration, err := config.Load()
			if err != nil {
				t.Fatal(err)
			}
			configuration.Disclosure.Provider = provider
			if err := config.Save(configuration); err != nil {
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
			// Unreported files are deliberately outside the publication allowlist.
			for _, name := range []string{"HOME/secret", "cache/secret", "private.pkl", "artifacts/not-reported.json"} {
				path := filepath.Join(inspection.Path, name)
				os.MkdirAll(filepath.Dir(path), 0755)
				os.WriteFile(path, []byte("secret"), 0600)
			}
			for _, format := range []string{"waldo", "huggingface", "mlx", "gguf", "ollama"} {
				t.Run(format, func(t *testing.T) {
					destination := filepath.Join(t.TempDir(), "export")
					stdout.Reset()
					stderr.Reset()
					code := Run([]string{"model", "export", "fixture", destination, "--format", format, "--allow-incomplete"}, &stdout, &stderr)
					allowed := format == "waldo" || format == "huggingface" && profile == "huggingface"
					if !allowed {
						if code == 0 || !strings.Contains(stderr.String(), "external") {
							t.Fatalf("expected external refusal: %d %s", code, stderr.String())
						}
						return
					}
					if code != 0 {
						t.Fatalf("export: %s", stderr.String())
					}
					filepath.WalkDir(destination, func(path string, d os.DirEntry, err error) error {
						if err != nil {
							t.Fatal(err)
						}
						if !d.IsDir() {
							rel, _ := filepath.Rel(destination, path)
							if strings.Contains(rel, "checkpoints/") || strings.Contains(rel, "HOME/") || strings.Contains(rel, "cache/") || strings.HasSuffix(rel, ".pkl") || strings.Contains(rel, "not-reported") {
								t.Errorf("private file shipped: %s", rel)
							}
						}
						return nil
					})
					pulled, err := (model.Puller{Root: filepath.Join(t.TempDir(), "models")}).PullDirectory("imported", destination, model.OriginSource{Provider: "fixture"})
					if err != nil {
						t.Fatal(err)
					}
					if pulled.Model.ID != inspection.Model.ID || !reflect.DeepEqual(pulled.Plan, inspection.Plan) || !reflect.DeepEqual(pulled.RunBOMs, inspection.RunBOMs) || !reflect.DeepEqual(pulled.Runs, inspection.Runs) {
						t.Fatal("import changed external plan or full run records")
					}
					if err := model.CheckHistory(pulled); err != nil {
						t.Fatal(err)
					}
					originalClosure, _ := model.ModelClosure(inspection)
					closure, _ := model.ModelClosure(pulled)
					if !reflect.DeepEqual(closure, originalClosure) {
						t.Fatal("closure changed")
					}
					if format == "huggingface" {
						server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
							if strings.HasPrefix(r.URL.Path, "/api/models/") {
								json.NewEncoder(w).Encode(map[string]any{"id": "test/external", "sha": strings.Repeat("a", 40), "siblings": []map[string]any{{"rfilename": "MODEL.json"}}})
								return
							}
							prefix := "/test/external/resolve/" + strings.Repeat("a", 40) + "/"
							if !strings.HasPrefix(r.URL.Path, prefix) {
								http.NotFound(w, r)
								return
							}
							http.ServeFile(w, r, filepath.Join(destination, strings.TrimPrefix(r.URL.Path, prefix)))
						}))
						defer server.Close()
						remote, err := (model.Puller{Root: filepath.Join(t.TempDir(), "remote"), Endpoint: server.URL}).Pull(context.Background(), "alias", "huggingface://test/external@"+strings.Repeat("a", 40))
						if err != nil {
							t.Fatal(err)
						}
						if remote.Model.ID != inspection.Model.ID {
							t.Fatal("hub import changed identity")
						}

						for _, name := range []string{"LINEAGE.json", "TRAINING-CLOSURE.json", "provenance-" + inspection.Model.Runs[0].BOMSHA256 + ".json"} {
							if _, err := os.Stat(filepath.Join(destination, name)); err != nil {
								t.Fatal(err)
							}
						}
						var envelope struct{ Subject, Format string }
						data, _ := os.ReadFile(filepath.Join(destination, "BOM.json"))
						json.Unmarshal(data, &envelope)
						if envelope.Subject != "model-release" || envelope.Format != "huggingface" {
							t.Fatal("wrong release envelope")
						}
					}
				})
			}
			for _, export := range []func(context.Context, model.Inspection, string, modelexport.Options) (string, error){modelexport.ExportMLX, modelexport.ExportGGUF, modelexport.ExportOllama} {
				if _, err := export(context.Background(), inspection, filepath.Join(t.TempDir(), "bad"), modelexport.Options{}); err == nil {
					t.Fatal("direct export accepted external model")
				}
			}
		})
	}
}

func TestExternalHuggingFaceExportHooksAndFinalize(t *testing.T) {
	compose, root := externalCLIFixture(t, "huggingface")
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
		t.Fatal(stderr.String())
	}
	inspection, err := model.Inspect(root, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	options := modelexport.Options{EUBOM: []byte(`{}`), Attribution: []byte("attribution")}
	calls := 0
	options.Finalize = func(directory string) error {
		calls++
		if _, err := os.Stat(filepath.Join(directory, "BOM.json")); err != nil {
			t.Fatal(err)
		}
		return fmt.Errorf("signing failed")
	}
	destination := filepath.Join(t.TempDir(), "release")
	if _, err := modelexport.ExportHuggingFace(context.Background(), inspection, destination, options); err == nil || !strings.Contains(err.Error(), "signing failed") {
		t.Fatal(err)
	}
	if calls != 1 {
		t.Fatal("finalizer not called")
	}
	if _, err := os.Stat(destination); !os.IsNotExist(err) {
		t.Fatal("failed signing published release")
	}
	options.Finalize = nil
	for _, key := range []string{"auto_map", "_attn_implementation_internal", "trust_remote_code", "custom_pipelines", "_auto_class"} {
		t.Run(key, func(t *testing.T) {
			data := []byte(`{"nested":[{"` + key + `":true}]}`)
			for n, a := range inspection.Runs[0].Observation.Artifacts {
				if strings.HasSuffix(a.Path, "/config.json") {
					a.SHA256 = application.Digest(data)
					a.Bytes = int64(len(data))
					inspection.Runs[0].Observation.Artifacts[n] = a
					path := filepath.Join(inspection.Path, filepath.Dir(inspection.BOM.Runs[0].RunBOM), a.Path)
					if err := os.WriteFile(path, data, 0644); err != nil {
						t.Fatal(err)
					}
				}
			}
			if _, err := modelexport.ExportHuggingFace(context.Background(), inspection, filepath.Join(t.TempDir(), "release"), options); err == nil || !strings.Contains(err.Error(), "remote-code hook") {
				t.Fatalf("unsafe configuration: %v", err)
			}
		})
	}
}
