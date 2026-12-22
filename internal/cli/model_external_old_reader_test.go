// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"context"
	"debug/buildinfo"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/evaluation"
	"github.com/openwaldo/waldo/internal/model"
)

// These assets deliberately pass the old reader's Llama, tokenizer and tensor
// checks. The refusal must come from exported provenance, not model_type.
const oldReaderLlamaConfig = `{"model_type":"llama","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":259,"max_position_embeddings":32,"tie_word_embeddings":true,"torch_dtype":"float32","rms_norm_eps":0.00001,"rope_theta":10000,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0}`
const oldReaderTokenizerConfig = `{"tokenizer_class":"OpenWALDOTokenizer","bos_token":"<bos>","eos_token":"<eos>","pad_token":"<pad>"}`
const oldReaderWeights = `def weights(value):
    shapes = {'model.embed_tokens.weight': [259, 4], 'model.norm.weight': [4]}
    for name, shape in {'self_attn.q_proj': [4, 4], 'self_attn.k_proj': [2, 4], 'self_attn.v_proj': [2, 4], 'self_attn.o_proj': [4, 4], 'input_layernorm': [4], 'mlp.gate_proj': [8, 4], 'mlp.up_proj': [8, 4], 'mlp.down_proj': [4, 8], 'post_attention_layernorm': [4]}.items():
        shapes['model.layers.0.' + name + '.weight'] = shape
    header, payload = {}, b''
    for name, shape in sorted(shapes.items()):
        data = struct.pack('<f', value) * math.prod(shape)
        header[name] = dict(dtype='F32', shape=shape, data_offsets=[len(payload), len(payload) + len(data)])
        payload += data
    encoded = json.dumps(header).encode()
    encoded += b' ' * (-len(encoded) % 8)
    return struct.pack('<Q', len(encoded)) + encoded + payload
`

func externalLlamaRelease(t *testing.T) (string, model.Inspection) {
	t.Helper()
	published := fmt.Sprintf("artifact, save(begin['paths']['artifacts'], 'config.json', b'%s', 'configuration', 'json'), save(begin['paths']['artifacts'], 'tokenizer.json', b'{}', 'tokenizer', 'json'), save(begin['paths']['artifacts'], 'tokenizer_config.json', b'%s', 'tokenizer', 'json')", oldReaderLlamaConfig, oldReaderTokenizerConfig)
	compose, root := externalCLIFixture(t, "huggingface", published, oldReaderWeights)
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "train", "fixture", compose}, &stdout, &stderr); code != 0 {
		t.Fatalf("train: %s", &stderr)
	}
	inspection, err := model.Inspect(root, "fixture")
	if err != nil {
		t.Fatal(err)
	}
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
	release := filepath.Join(t.TempDir(), "release")
	stdout.Reset()
	stderr.Reset()
	if code := Run([]string{"model", "export", "fixture", release, "--format", "huggingface", "--allow-incomplete"}, &stdout, &stderr); code != 0 {
		t.Fatalf("export: %s", &stderr)
	}
	return release, inspection
}

func TestExternalLlamaReleaseCurrentReader(t *testing.T) {
	release, original := externalLlamaRelease(t)
	imported, err := (model.Puller{Root: t.TempDir()}).PullDirectory("imported", release, model.OriginSource{})
	if err != nil {
		t.Fatal(err)
	}
	if imported.Model.ID != original.Model.ID {
		t.Fatal("import changed model identity")
	}
	if err := model.CheckHistory(imported); err != nil {
		t.Fatal(err)
	}
	remote, err := (model.Puller{Root: t.TempDir(), Endpoint: oldReaderHub(t, release)}).Pull(context.Background(), "remote", "huggingface://test/external")
	if err != nil {
		t.Fatal(err)
	}
	if remote.Model.ID != original.Model.ID {
		t.Fatal("hub import changed model identity")
	}
	if err := model.CheckHistory(remote); err != nil {
		t.Fatal(err)
	}
	closure, err := model.ModelClosure(imported)
	if err != nil || !closure.Complete || len(closure.Corpora) != 1 {
		t.Fatalf("closure: %+v, %v", closure, err)
	}
}

func TestPinnedOldReaderRefusesExternalHuggingFaceRelease(t *testing.T) {
	binary := os.Getenv("WALDO_OLD_BINARY")
	if binary == "" {
		t.Skip("set WALDO_OLD_BINARY to the c07ed8a binary built by testing/build-old-reader.sh")
	}
	info, err := buildinfo.ReadFile(binary)
	if err != nil {
		t.Fatal(err)
	}
	settings := map[string]string{}
	for _, setting := range info.Settings {
		settings[setting.Key] = setting.Value
	}
	if settings["vcs.revision"] != "c07ed8a41c144474a67f252952fe3dd32c672f89" || settings["vcs.modified"] != "false" {
		t.Fatalf("old binary is not a clean pinned build; use testing/build-old-reader.sh: %v", settings)
	}
	release, inspection := externalLlamaRelease(t)
	endpoint := oldReaderHub(t, release)
	t.Setenv("HF_ENDPOINT", endpoint)
	t.Setenv("HF_TOKEN", "")
	t.Setenv("HUGGING_FACE_HUB_TOKEN", "")
	run := func(args ...string) (string, error) {
		t.Helper()
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, binary, args...)
		output, err := cmd.CombinedOutput()
		t.Logf("old waldo %s: %v\n%s", strings.Join(args, " "), err, output)
		return string(output), err
	}
	output, err := run("model", "pull", "old-import", "huggingface://test/external")
	if err == nil || !strings.Contains(output, "does not hash to the run BOM it names") {
		t.Fatalf("expected provenance refusal: %v\n%s", err, output)
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(inspection.Path), "old-import")); !os.IsNotExist(err) {
		t.Fatal("refusal published a model")
	}
	// Positive control: identical runtime assets without WALDO metadata import.
	plain := t.TempDir()
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"} {
		raw, err := os.ReadFile(filepath.Join(release, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(plain, name), raw, 0644); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("HF_ENDPOINT", oldReaderHub(t, plain))
	if output, err := run("model", "pull", "plain-control", "huggingface://test/external"); err != nil {
		t.Fatalf("Llama control failed: %v\n%s", err, output)
	}
	// The old CLI has no model lineage command. Summary and BOM are its public
	// inspection surfaces. Gate must reject the external records before scoring.
	eval, err := evaluation.NewBOM("fixture", "multiple-choice", "test", inspection.RunBOMs[0].CorpusBOM, []evaluation.Metric{{Name: "accuracy", Direction: "max", Threshold: 0.5}}, evaluation.OverlapLimit{FuzzyRatio: 0.8, ShingleWords: 13})
	if err != nil {
		t.Fatal(err)
	}
	evalPath, resultsPath := filepath.Join(t.TempDir(), "evaluation.json"), filepath.Join(t.TempDir(), "results.json")
	raw, err := json.Marshal(eval)
	if err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, evalPath, string(raw))
	digest, err := eval.SHA256()
	if err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, resultsPath, fmt.Sprintf(`{"kind":"openwaldo-evaluation-results","schema":1,"evaluation_bom_sha256":%q,"results":[{"metric":"accuracy","value":1}]}`, digest))
	for _, args := range [][]string{{"model", "summary", release}, {"model", "bom", release}, {"model", "gate", release, evalPath, resultsPath, filepath.Join(t.TempDir(), "gate.json")}} {
		output, err := run(args...)
		if err == nil || !strings.Contains(output, "invalid model record") {
			t.Fatalf("external inspection accepted or wrong refusal: %v\n%s", err, output)
		}
	}
}

// Advertise the complete export, as a hub does; do not accidentally omit the
// provenance files whose canonical identity makes old readers fail closed.
func oldReaderHub(t *testing.T, directory string) string {
	t.Helper()
	entries, err := os.ReadDir(directory)
	if err != nil {
		t.Fatal(err)
	}
	var siblings []map[string]any
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			t.Fatal(err)
		}
		siblings = append(siblings, map[string]any{"rfilename": entry.Name(), "size": info.Size()})
	}
	revision := strings.Repeat("a", 40)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/test/external/revision/") {
			json.NewEncoder(w).Encode(map[string]any{"id": "test/external", "sha": revision, "siblings": siblings})
			return
		}
		prefix := "/test/external/resolve/" + revision + "/"
		if !strings.HasPrefix(r.URL.Path, prefix) {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, filepath.Join(directory, strings.TrimPrefix(r.URL.Path, prefix)))
	}))
	t.Cleanup(server.Close)
	return server.URL
}
