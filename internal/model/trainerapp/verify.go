// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package trainerapp

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	"github.com/openwaldo/waldo/internal/modelweights"
	"github.com/openwaldo/waldo/internal/training"
)

func integrity(err error) error {
	if err == nil {
		return nil
	}
	if training.IsNonRetryableWorkerError(err) {
		return err
	}
	class := training.WorkerErrorArtifactIntegrity
	if errors.Is(err, modelweights.ErrNonFinite) {
		class = training.WorkerErrorNumericalIntegrity
	}
	return &training.WorkerError{Class: class, Message: err.Error()}
}

// VerifyPublished checks all declarations under a rooted directory. WALDO
// publishes only Safetensors weights and JSON configuration/tokenizer assets;
// an allowlist avoids guessing whether arbitrary bytes might be a pickle.
// Checkpoint files are private and intentionally use a different verifier.
func VerifyPublished(directory string, artifacts []Artifact) error {
	return verifyPublished(directory, artifacts, "")
}

func verifyPublished(directory string, artifacts []Artifact, profile string) error {
	if err := validateArtifacts(artifacts); err != nil {
		return integrity(err)
	}
	root, err := os.OpenRoot(directory)
	if err != nil {
		return integrity(err)
	}
	defer root.Close()
	weights, config, tokenizer := false, false, false
	for _, a := range artifacts {
		if strings.Contains(a.Path, "\\") {
			return integrity(fmt.Errorf("nonportable artifact path %q", a.Path))
		}
		switch a.Role {
		case "weights":
			if a.Format != "safetensors" {
				return integrity(fmt.Errorf("published weights require safetensors"))
			}
			if weights || a.Path != "model.safetensors" {
				return integrity(fmt.Errorf("external models require exactly one model.safetensors"))
			}
			weights = true
		case "configuration", "tokenizer":
			if a.Format != "json" {
				return integrity(fmt.Errorf("published %s requires JSON", a.Role))
			}
		default:
			return integrity(fmt.Errorf("unsupported published role %q", a.Role))
		}
		if err := verifyPublishedFile(root, a, profile); err != nil {
			return integrity(fmt.Errorf("artifact %s: %w", a.Path, err))
		}
		config = config || a.Path == "config.json"
		tokenizer = tokenizer || a.Path == "tokenizer.json"
	}
	if profile == "huggingface" && (!config || !tokenizer) {
		return integrity(fmt.Errorf("huggingface output requires config.json and tokenizer.json"))
	}
	if !weights {
		return integrity(fmt.Errorf("published artifacts require weights"))
	}
	return nil
}
func verifyPublishedFile(root *os.Root, a Artifact, profile string) error {
	f, err := root.Open(a.Path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() != a.Bytes {
		return fmt.Errorf("not regular or size mismatch")
	}
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return err
	}
	if n != a.Bytes || hex.EncodeToString(h.Sum(nil)) != a.SHA256 {
		return fmt.Errorf("hash/size mismatch")
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return err
	}
	if a.Format == "safetensors" {
		return modelweights.VerifyFinite(f)
	}
	// JSON assets are bounded independently of potentially very large weights.
	if a.Bytes > 16<<20 {
		return fmt.Errorf("JSON artifact exceeds 16 MiB")
	}
	raw, err := io.ReadAll(io.LimitReader(f, 16<<20+1))
	if err != nil {
		return err
	}
	if !json.Valid(raw) {
		return fmt.Errorf("invalid JSON artifact (pickle is not publishable)")
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return err
	}
	if err := verifyConfiguration(value); err != nil {
		return err
	}
	if profile == "huggingface" && a.Path == "config.json" {
		object, _ := value.(map[string]any)
		modelType, _ := object["model_type"].(string)
		if strings.TrimSpace(modelType) == "" {
			return fmt.Errorf("huggingface config.json requires a non-empty string model_type")
		}
	}
	return nil
}

func verifyConfiguration(value any) error {
	switch v := value.(type) {
	case map[string]any:
		for key, item := range v {
			switch key {
			case "auto_map", "trust_remote_code", "custom_pipelines", "_auto_class",
				"_attn_implementation", "_attn_implementation_internal", "attn_implementation",
				"_experts_implementation", "_experts_implementation_internal", "experts_implementation",
				"quantization_config":
				return fmt.Errorf("published JSON contains remote-code hook %s", key)
			}
			if err := verifyConfiguration(item); err != nil {
				return err
			}
		}
	case []any:
		for _, item := range v {
			if err := verifyConfiguration(item); err != nil {
				return err
			}
		}
	}
	return nil
}

func verifyCompletionFiles(c Complete, b Begin, candidates map[int64]CheckpointReference, observed []Evaluation) error {
	selection := c.SelectedCheckpoint
	if selection == nil {
		return integrity(fmt.Errorf("missing checkpoint selection"))
	}
	ref, ok := candidates[selection.Step]
	if !ok {
		return integrity(fmt.Errorf("selected checkpoint was not persisted"))
	}
	selected, err := LoadCheckpoint(b, ref)
	if err != nil {
		return integrity(err)
	}
	if selected.Tokens != selection.Tokens {
		return integrity(fmt.Errorf("selected checkpoint token mismatch"))
	}
	completed := map[int64]Evaluation{}
	for _, e := range c.Evaluations {
		if _, ok := completed[e.Step]; ok {
			return integrity(fmt.Errorf("duplicate completion evaluation"))
		}
		completed[e.Step] = e
	}
	for _, e := range observed {
		if reported, ok := completed[e.Step]; !ok || reported != e {
			return integrity(fmt.Errorf("completion changed or omitted observed evaluation"))
		}
	}
	for _, e := range append(append([]Evaluation(nil), observed...), c.Evaluations...) {
		ref, ok := candidates[e.Step]
		if !ok {
			return integrity(fmt.Errorf("evaluation has no persisted checkpoint at step %d", e.Step))
		}
		resume, err := LoadCheckpoint(b, ref)
		if err != nil {
			return integrity(err)
		}
		if resume.Tokens != e.Tokens {
			return integrity(fmt.Errorf("evaluation checkpoint token mismatch"))
		}
	}
	// A completion cannot omit a better candidate already observed by WALDO.
	if b.EvaluationSet.Records > 0 {
		s := c.SelectedCheckpoint
		for _, e := range observed {
			if b.Data.ArtifactSelection != "final" && (e.Loss < s.Value || e.Loss == s.Value && e.Step < s.Step) {
				return integrity(fmt.Errorf("completion omitted a better evaluated checkpoint"))
			}
		}
		if c.ArtifactEvaluation == nil {
			return integrity(fmt.Errorf("missing published artifact evaluation"))
		}
		e := *c.ArtifactEvaluation
		if err := validateEvaluation(e, b); err != nil {
			return integrity(err)
		}
		if e.Step != s.Step || e.Tokens != s.Tokens || math.Abs(e.Loss-s.Value) > math.Max(0.02, 0.01*math.Abs(s.Value)) {
			return integrity(fmt.Errorf("published artifact loss differs from selected checkpoint"))
		}
	} else if c.ArtifactEvaluation != nil {
		return integrity(fmt.Errorf("artifact evaluation without held-out pins"))
	}
	return verifyPublished(b.Paths.Artifacts, c.Artifacts, c.ArtifactProfile)
}
