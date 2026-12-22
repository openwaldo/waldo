// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"bytes"
	"encoding/json"
	"fmt"
	"path"
	"reflect"
	"regexp"
	"strings"

	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/training"
	"gopkg.in/yaml.v3"
)

const ExternalPlanKind = "waldo-external-model-plan"
const ExternalModelKind = "waldo-external-model"
const ExternalRunKind = "waldo-external-training-run"
const ExternalBOMKind = "openwaldo-external-bom"

type ApplicationSource = application.Source
type TrainerApplication struct {
	Source      ApplicationSource `json:"source" yaml:"source"`
	Environment string            `json:"environment" yaml:"environment"`
}
type TokenizerApplication struct {
	Source        ApplicationSource `json:"source" yaml:"source"`
	Environment   string            `json:"environment,omitempty" yaml:"environment,omitempty"`
	Configuration map[string]any    `json:"configuration" yaml:"configuration"`
}
type ApplicationSourcePin struct {
	Source         ApplicationSource `json:"source"`
	Tree           string            `json:"tree"`
	ManifestSHA256 string            `json:"manifest_sha256"`
}
type ApplicationEnvironment = pythonenv.Identity
type TrainerSchemas struct {
	ArchitectureDocument string `json:"architecture_document"`
	ParametersDocument   string `json:"parameters_document"`
	ArchitectureSHA256   string `json:"architecture_sha256"`
	ParametersSHA256     string `json:"parameters_sha256"`
}
type TokenizerIdentity struct {
	SchemaDocument      string                  `json:"schema_document,omitempty"`
	Source              ApplicationSourcePin    `json:"source"`
	Environment         *ApplicationEnvironment `json:"environment,omitempty"`
	Configuration       map[string]any          `json:"configuration"`
	ConfigurationSHA256 string                  `json:"configuration_sha256"`
	SchemaSHA256        string                  `json:"schema_sha256"`
	Name                string                  `json:"name"`
	VocabularySize      int64                   `json:"vocabulary_size"`
	SpecialTokens       map[string]int64        `json:"special_tokens"`
	Deterministic       bool                    `json:"deterministic"`
}

// ExternalArchitecture is opaque JSON, selected by the enclosing document's
// discriminator before decoding. Native architecture serialization is unchanged.
type ExternalArchitecture struct{ Values map[string]any }

func (a Architecture) MarshalJSON() ([]byte, error) {
	if a.External != nil {
		return json.Marshal(a.External.Values)
	}
	type plain Architecture
	return json.Marshal(plain(a))
}
func (a Architecture) MarshalYAML() (any, error) {
	if a.External != nil {
		return a.External.Values, nil
	}
	type plain Architecture
	return plain(a), nil
}

func decodeJSON(data []byte, target any, strict bool) error {
	d := json.NewDecoder(bytes.NewReader(data))
	d.UseNumber()
	if strict {
		d.DisallowUnknownFields()
	}
	return d.Decode(target)
}

func decodeArchitectureDocument(data []byte, target any, external bool, strict bool) (*ExternalArchitecture, error) {
	if !external {
		return nil, decodeJSON(data, target, strict)
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	var values map[string]any
	if err := decodeJSON(fields["architecture"], &values, false); err != nil {
		return nil, fmt.Errorf("external architecture: %w", err)
	}
	if values == nil {
		return nil, fmt.Errorf("external architecture must be an object")
	}
	fields["architecture"] = json.RawMessage(`{}`)
	normalized, err := json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	if err := decodeJSON(normalized, target, strict); err != nil {
		return nil, err
	}
	return &ExternalArchitecture{values}, nil
}

func (c *Compose) UnmarshalJSON(data []byte) error {
	var header struct {
		Trainer json.RawMessage `json:"trainer"`
	}
	if err := json.Unmarshal(data, &header); err != nil {
		return err
	}
	external := len(header.Trainer) != 0 && string(header.Trainer) != "null"

	var raw struct {
		Stages []struct {
			Parameters map[string]json.RawMessage `json:"parameters"`
		} `json:"stages"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	for _, stage := range raw.Stages {
		var keys []string
		for key := range stage.Parameters {
			keys = append(keys, key)
		}
		if err := training.CheckExternalParameterFields(keys, external); err != nil {
			return err
		}
	}

	type plain Compose
	var value plain
	architecture, err := decodeArchitectureDocument(data, &value, external, true)
	if err != nil {
		return err
	}
	value.Architecture.External = architecture
	for i := range value.Stages {
		value.Stages[i].external = external
		if external && value.Stages[i].Parameters.ExternalTrainerParameters == nil {
			value.Stages[i].Parameters.ExternalTrainerParameters = map[string]any{}
		}
	}
	*c = Compose(value)
	return nil
}
func (c *Compose) UnmarshalYAML(node *yaml.Node) error {
	// Decode the native structure strictly, replacing only the opaque architecture.
	copyNode := *node
	copyNode.Content = append([]*yaml.Node(nil), node.Content...)
	external := false
	for i := 0; i+1 < len(node.Content); i += 2 {
		if node.Content[i].Value == "trainer" && node.Content[i+1].Tag != "!!null" {
			external = true
		}
	}

	var raw struct {
		Stages []struct {
			Parameters map[string]any `yaml:"parameters"`
		} `yaml:"stages"`
	}
	if err := node.Decode(&raw); err != nil {
		return err
	}
	for _, stage := range raw.Stages {
		var keys []string
		for key := range stage.Parameters {
			keys = append(keys, key)
		}
		if err := training.CheckExternalParameterFields(keys, external); err != nil {
			return err
		}
	}
	var architecture *ExternalArchitecture
	if external {

		for i := 0; i+1 < len(node.Content); i += 2 {
			if node.Content[i].Value == "architecture" {
				var values map[string]any
				if err := node.Content[i+1].Decode(&values); err != nil {
					return err
				}
				if values == nil {
					return fmt.Errorf("external architecture must be an object")
				}
				architecture = &ExternalArchitecture{values}
				copyNode.Content[i+1] = &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
			}
		}
	}
	data, err := yaml.Marshal(&copyNode)
	if err != nil {
		return err
	}
	type plain Compose
	var value plain
	d := yaml.NewDecoder(bytes.NewReader(data))
	d.KnownFields(true)
	if err := d.Decode(&value); err != nil {
		return err
	}
	value.Architecture.External = architecture
	for i := range value.Stages {
		value.Stages[i].external = external
		if external && value.Stages[i].Parameters.ExternalTrainerParameters == nil {
			value.Stages[i].Parameters.ExternalTrainerParameters = map[string]any{}
		}
	}
	*c = Compose(value)
	return nil
}
func (p *Plan) UnmarshalJSON(data []byte) error {
	var h struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &h); err != nil {
		return err
	}
	type plain Plan
	var value plain
	a, err := decodeArchitectureDocument(data, &value, h.Kind == ExternalPlanKind, h.Kind == ExternalPlanKind)
	if err != nil {
		return err
	}
	value.Architecture.External = a
	*p = Plan(value)
	return nil
}
func (p *ModelRecord) UnmarshalJSON(data []byte) error {
	var h struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &h); err != nil {
		return err
	}
	type plain ModelRecord
	var value plain
	a, err := decodeArchitectureDocument(data, &value, h.Kind == ExternalModelKind, h.Kind == ExternalModelKind)
	if err != nil {
		return err
	}
	value.Architecture.External = a
	*p = ModelRecord(value)
	return nil
}

var gitObjectHash = regexp.MustCompile(`^(?:[0-9a-f]{40}|[0-9a-f]{64})$`)
var sha256Pattern = regexp.MustCompile(`^[0-9a-f]{64}$`)

func (s ApplicationSourcePin) Validate() error {
	if err := s.Source.Validate(); err != nil {
		return err
	}
	if !gitObjectHash.MatchString(s.Tree) || !sha256Pattern.MatchString(s.ManifestSHA256) {
		return fmt.Errorf("invalid application tree or manifest pin")
	}
	return nil
}
func (c Compose) validateApplications() error {
	if c.Trainer == nil {
		if c.Tokenizer != nil || c.Architecture.External != nil {
			return fmt.Errorf("external tokenizer or architecture requires a top-level trainer")
		}
		return nil
	}
	if err := c.Trainer.Source.Validate(); err != nil {
		return err
	}
	if !validName.MatchString(c.Trainer.Environment) {
		return fmt.Errorf("trainer requires a named environment")
	}
	if c.Architecture.External == nil {
		return fmt.Errorf("external trainer requires an opaque architecture object")
	}
	if _, err := json.Marshal(c.Architecture.External.Values); err != nil {
		return fmt.Errorf("external architecture must be JSON-compatible: %w", err)
	}
	if c.Join != nil {
		return fmt.Errorf("model join does not support external trainers")
	}
	if c.Base != nil && (len(c.Base.Merge) > 0 || c.Base.Source != "" || c.Base.OriginSHA256 != "") {
		return fmt.Errorf("external trainer base must be an external model with the same trainer source and architecture hash; base.merge and origin sources are unsupported")
	}
	if c.Tokenizer != nil {
		if err := c.Tokenizer.Source.Validate(); err != nil {
			return err
		}
		if c.Tokenizer.Environment != "" && !validName.MatchString(c.Tokenizer.Environment) {
			return fmt.Errorf("invalid tokenizer environment")
		}
	}
	return nil
}

func validateExternalPlan(p Plan) error {
	if p.Kind != ExternalPlanKind || p.Schema != 1 || p.Trainer == nil || p.Environment == nil || p.TrainerSchemas == nil || p.Architecture.External == nil {
		return fmt.Errorf("incomplete external model plan")
	}
	if !validName.MatchString(p.Name) || len(p.Stages) == 0 {
		return fmt.Errorf("external plan requires a valid name and stages")
	}
	if err := p.Interaction.Validate(); err != nil {
		return err
	}
	if err := p.Trainer.Validate(); err != nil {
		return err
	}
	if err := p.Environment.Validate(); err != nil {
		return err
	}
	if !sha256Pattern.MatchString(p.TrainerSchemas.ArchitectureSHA256) || !sha256Pattern.MatchString(p.TrainerSchemas.ParametersSHA256) {
		return fmt.Errorf("invalid trainer schema pins")
	}
	a, err := application.CompileSchema([]byte(p.TrainerSchemas.ArchitectureDocument), true)
	if err != nil {
		return fmt.Errorf("pinned architecture schema: %w", err)
	}
	schema, err := application.CompileSchema([]byte(p.TrainerSchemas.ParametersDocument), false)
	if err != nil {
		return fmt.Errorf("pinned trainer parameter schema: %w", err)
	}
	if a.SHA256() != p.TrainerSchemas.ArchitectureSHA256 || schema.SHA256() != p.TrainerSchemas.ParametersSHA256 {
		return fmt.Errorf("pinned schema hash mismatch")
	}
	if err = a.Validate(p.Architecture.External.Values); err != nil {
		return fmt.Errorf("external architecture: %w", err)
	}
	if p.Output != "safetensors" && p.Output != "huggingface" {
		return fmt.Errorf("invalid external output profile")
	}
	if p.OriginBOMSHA256 != "" {
		return fmt.Errorf("external model cannot use an origin base")
	}
	if hash, err := hashJSON(p.Architecture); err != nil || hash != p.ArchitectureSHA256 {
		return fmt.Errorf("external architecture hash mismatch")
	}
	if p.Tokenizer != nil {
		t := p.Tokenizer
		if err := t.Source.Validate(); err != nil {
			return err
		}
		if t.Environment != nil {
			if err := t.Environment.Validate(); err != nil {
				return err
			}
		}
		if hash, err := hashJSON(t.Configuration); err != nil || hash != t.ConfigurationSHA256 || !sha256Pattern.MatchString(t.SchemaSHA256) || t.VocabularySize <= 0 || !t.Deterministic {
			return fmt.Errorf("invalid tokenizer identity")
		}
		if t.SchemaDocument != "" {
			schema, err := application.CompileSchema([]byte(t.SchemaDocument), false)
			if err != nil {
				return err
			}
			if schema.SHA256() != t.SchemaSHA256 {
				return fmt.Errorf("tokenizer schema hash mismatch")
			}
			if err = schema.Validate(t.Configuration); err != nil {
				return err
			}
		}
		special := map[string]int{}
		for key, id := range t.SpecialTokens {
			special[key] = int(id)
		}
		if err := (application.TokenizerFacts{Name: t.Name, VocabularySize: int(t.VocabularySize), SpecialTokens: special, Deterministic: t.Deterministic}).Validate(); err != nil {
			return err
		}
		for _, id := range t.SpecialTokens {
			if id < 0 || id >= t.VocabularySize {
				return fmt.Errorf("invalid tokenizer special token")
			}
		}
	}
	names := map[string]bool{}
	for _, stage := range p.Stages {
		if !validName.MatchString(stage.Name) || names[stage.Name] || !sha256Pattern.MatchString(stage.CorpusBOMSHA256) {
			return fmt.Errorf("invalid external plan stage")
		}
		names[stage.Name] = true
		if stage.Type != "pre-training" && stage.Type != "fine-tuning" && stage.Type != "alignment" && stage.Type != "other" {
			return fmt.Errorf("unsupported external stage type %q", stage.Type)
		}
		if stage.Objective != "causal-language-modeling" && stage.Objective != "assistant-response-modeling" {
			return fmt.Errorf("unsupported external stage objective %q", stage.Objective)
		}
		if stage.Conversation.Template != "" {
			if err := stage.Conversation.Validate(); err != nil {
				return err
			}
			if stage.Conversation.Template != p.Interaction.Template {
				return fmt.Errorf("external stage conversation does not match model interaction")
			}
		} else if stage.Objective == "assistant-response-modeling" {
			return fmt.Errorf("assistant-response-modeling requires conversation transformation")
		}

		if _, err := training.ResolveExternalParameters(stage.Parameters, true, 0); err != nil {
			return err
		}
		if err := schema.Validate(stage.Parameters.ExternalTrainerParameters); err != nil {
			return fmt.Errorf("stage %s pinned trainer schema: %w", stage.Name, err)
		}
		if stage.Parameters.ExternalTrainerParameters == nil {
			return fmt.Errorf("external plan requires resolved external_trainer_parameters")
		}
		if hash, err := hashJSON(stage.Parameters.ExternalTrainerParameters); err != nil || hash != stage.ExternalTrainerParametersSHA256 {
			return fmt.Errorf("external trainer parameters hash mismatch")
		}
	}
	return nil
}

func validateExternalRun(b RunBOM) error {
	if b.Kind != ExternalBOMKind || b.Schema != 1 || b.Subject != "training-run" || b.Execution.External == nil || b.Parameters.ExternalTrainerParameters == nil {
		return fmt.Errorf("incomplete external run BOM")
	}
	if hash, err := hashJSON(b.Parameters.ExternalTrainerParameters); err != nil || hash != b.ExternalTrainerParametersSHA256 {
		return fmt.Errorf("external trainer parameters hash mismatch")
	}
	p := b.Parameters
	if p.Optimizer != (training.Optimizer{}) || p.Schedule != (training.Schedule{}) || p.LearningRate != 0 || p.GradientAccumulation != 0 || p.ComputePrecision != "" || p.Compile || p.ActivationCheckpointing {
		return fmt.Errorf("external run contains built-in trainer settings")
	}
	if err := training.ValidateExternalParameters(training.Parameters{ExternalTrainerParameters: p.ExternalTrainerParameters}); err != nil {
		return err
	}
	if err := training.ValidateResolvedExternalParameters(b.Parameters); err != nil {
		return err
	}
	if strings.ContainsAny(b.Execution.Runtime, "/\\") {
		return fmt.Errorf("published external runtime must not contain machine paths")
	}
	return b.Execution.External.Validate(b.Execution.WorldSize, b.Parameters.BatchSize)
}

// decodeLifecycleRecord dispatches before validation and hashing, including
// reads of exported provenance. Unknown kinds never become partial records.
func decodeLifecycleRecord(data []byte, target any) error {
	if err := json.Unmarshal(data, target); err != nil {
		return err
	}
	switch v := target.(type) {
	case *Plan:
		if v.Kind == ExternalPlanKind {
			return validateExternalPlan(*v)
		}
		if v.Kind != "waldo-model-plan" || v.Schema != 1 || v.Trainer != nil || v.Environment != nil || v.Tokenizer != nil || v.Architecture.External != nil {
			return fmt.Errorf("unsupported plan kind or schema")
		}
	case *RunBOM:
		if v.Kind == ExternalBOMKind {
			return validateExternalRun(*v)
		}
		if v.Kind != "openwaldo-bom" || v.Schema != 1 || v.Subject != "training-run" || v.Execution.External != nil || v.Parameters.ExternalTrainerParameters != nil {
			return fmt.Errorf("unsupported run BOM kind or schema")
		}
	case *ModelBOM:
		if v.Kind == ExternalBOMKind {
			for _, run := range v.Runs {
				if run.State != RunComplete || run.Simulated {
					continue
				}
				var artifacts []training.Artifact
				for _, a := range run.Artifacts {
					artifacts = append(artifacts, training.Artifact{Path: strings.TrimPrefix(a.Path, path.Dir(run.RunBOM)+"/"), SHA256: a.SHA256, Bytes: a.Bytes})
				}
				if err := validateExternalWeights(artifacts); err != nil {
					return err
				}
			}
		}
		if (v.Kind != "openwaldo-bom" && v.Kind != ExternalBOMKind) || v.Schema != 1 || v.Subject != "model" {
			return fmt.Errorf("unsupported model BOM kind or schema")
		}
	}
	return nil
}

func validateExternalRunPlan(b RunBOM, p Plan) error {
	if err := validateExternalRun(b); err != nil {
		return err
	}
	for _, stage := range p.Stages {
		if stage.Name == b.Stage {
			if stage.CorpusBOMSHA256 != b.CorpusBOMSHA256 || stage.Objective != b.Objective || stage.Type != b.StageType || stage.ExternalTrainerParametersSHA256 != b.ExternalTrainerParametersSHA256 || !reflect.DeepEqual(stage.Conversation, b.Conversation) {
				return fmt.Errorf("external run does not match its plan stage")
			}
			derived := int64(0)
			if stage.Parameters.Epochs > 0 && stage.Parameters.Steps == 0 && stage.Parameters.Tokens == 0 {
				derived = b.Parameters.Steps
			}
			expected, err := training.ResolveExternalParameters(stage.Parameters, false, derived)
			if err != nil {
				return err
			}
			expectedHash, err := hashJSON(expected)
			actualHash, actualErr := hashJSON(b.Parameters)
			if err != nil || actualErr != nil || expectedHash != actualHash {
				return fmt.Errorf("external run data parameters do not match its plan stage")
			}
			return nil
		}
	}
	return fmt.Errorf("external run has no matching plan stage")
}

func validateExternalWeights(artifacts []training.Artifact) error {
	count := 0
	for _, artifact := range artifacts {
		if strings.Contains(artifact.Path, "/checkpoints/") {
			continue
		}
		if strings.HasSuffix(artifact.Path, ".safetensors") {
			if artifact.Path != "artifacts/model.safetensors" {
				return fmt.Errorf("external models require one model.safetensors; multi-shard output is unsupported")
			}
			count++
		}
	}
	if count != 1 {
		return fmt.Errorf("external models require exactly one model.safetensors; multi-shard output is unsupported")
	}
	return nil
}

func (b *RunBOM) UnmarshalJSON(data []byte) error {
	var h struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &h); err != nil {
		return err
	}
	type plain RunBOM
	var value plain
	if err := decodeJSON(data, &value, h.Kind == ExternalBOMKind); err != nil {
		return err
	}
	*b = RunBOM(value)
	return nil
}
func (b *ModelBOM) UnmarshalJSON(data []byte) error {
	var h struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(data, &h); err != nil {
		return err
	}
	type plain ModelBOM
	var value plain
	if err := decodeJSON(data, &value, h.Kind == ExternalBOMKind); err != nil {
		return err
	}
	*b = ModelBOM(value)
	return nil
}

// PinExternalPlan finalizes resolved portable facts. Source/schema resolution
// must precede this call; it neither fetches nor executes an application.
// Runtime evidence has no field in Plan and therefore cannot affect its hash.
func PinExternalPlan(plan Plan) (Plan, string, error) {
	plan.Kind, plan.Schema = ExternalPlanKind, PlanSchema
	var err error
	plan.ArchitectureSHA256, err = hashJSON(plan.Architecture)
	if err != nil {
		return Plan{}, "", err
	}
	for i := range plan.Stages {
		plan.Stages[i].ExternalTrainerParametersSHA256, err = hashJSON(plan.Stages[i].Parameters.ExternalTrainerParameters)
		if err != nil {
			return Plan{}, "", err
		}
	}
	if err := validateExternalPlan(plan); err != nil {
		return Plan{}, "", err
	}
	// Detach mutable maps from callers after pinning them.
	data, err := json.Marshal(plan)
	if err != nil {
		return Plan{}, "", err
	}
	var pinned Plan
	if err := json.Unmarshal(data, &pinned); err != nil {
		return Plan{}, "", err
	}
	return pinned, sha256Hex(data), nil
}
