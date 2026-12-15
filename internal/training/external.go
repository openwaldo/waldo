// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"encoding/json"
	"fmt"
	"reflect"
	"regexp"
	"slices"
	"strings"

	"gopkg.in/yaml.v3"
)

// These settings belong to the application's schema, not WALDO's data policy.
var builtinTrainerFields = map[string]bool{
	"learning_rate": true, "optimizer": true, "schedule": true,
	"weight_decay": true, "warmup_steps": true, "warmdown_steps": true,
	"minimum_learning_rate_ratio": true, "gradient_accumulation_steps": true,
	"compute_precision": true, "activation_checkpointing": true, "compile": true,
	"parallelism": true,
}

// CheckExternalParameterFields checks presence, including explicit zero values.
func CheckExternalParameterFields(fields []string, external bool) error {
	for _, key := range fields {
		if !external && key == "external_trainer_parameters" {
			return fmt.Errorf("external_trainer_parameters requires a top-level trainer")
		}
		if external && builtinTrainerFields[key] {
			return fmt.Errorf("external stage parameters.%s must move into parameters.external_trainer_parameters", key)
		}
	}
	return nil
}

// ValidateExternalParameters reserves WALDO's shared fields at the map's top
// level. Nested application objects remain opaque until schema validation.
func ValidateExternalParameters(p Parameters) error {
	value, typ := reflect.ValueOf(p), reflect.TypeOf(p)
	for i := 0; i < typ.NumField(); i++ {
		key := strings.Split(typ.Field(i).Tag.Get("json"), ",")[0]
		if builtinTrainerFields[key] && !value.Field(i).IsZero() {
			return fmt.Errorf("external stage parameters.%s must move into parameters.external_trainer_parameters", key)
		}
		if key != "" && key != "external_trainer_parameters" && !builtinTrainerFields[key] {
			if _, exists := p.ExternalTrainerParameters[key]; exists {
				return fmt.Errorf("external_trainer_parameters cannot override shared field %q", key)
			}
		}
	}
	for _, key := range []string{"data", "evaluation", "requested_tokens", "planned_token_capacity", "global_batch_sequences", "filter", "corpora", "objective", "conversation"} {
		if _, exists := p.ExternalTrainerParameters[key]; exists {
			return fmt.Errorf("external_trainer_parameters cannot override shared field %q", key)
		}
	}
	_, err := json.Marshal(p.ExternalTrainerParameters)
	return err
}

// ResolveExternalParameters resolves only WALDO's stream policy. derivedSteps
// is used after epoch preflight; planning permits a not-yet-sized epoch stream.
func ResolveExternalParameters(p Parameters, planning bool, derivedSteps int64) (ResolvedParameters, error) {
	if err := ValidateExternalParameters(p); err != nil {
		return ResolvedParameters{}, err
	}
	steps, tokens, err := resolveTrainingBudget(p)
	if err != nil {
		return ResolvedParameters{}, err
	}
	if derivedSteps != 0 {
		if steps != 0 || tokens != 0 || derivedSteps < 1 {
			return ResolvedParameters{}, fmt.Errorf("derived steps require an epoch-only training budget")
		}
		steps = derivedSteps
	}
	if steps == 0 && planning {
		steps = max(int64(1), optionalInt64(p.CheckpointEvery), optionalInt64(p.EvaluateEvery))
	}
	if steps == 0 {
		return ResolvedParameters{}, fmt.Errorf("epoch-derived training steps have not been resolved")
	}
	resolved, err := resolveSharedParameters(p, steps, tokens)
	if err != nil {
		return ResolvedParameters{}, err
	}
	resolved.ExternalTrainerParameters = p.ExternalTrainerParameters
	return resolved, nil
}

// ExternalExecution is run evidence; none of these host or launch facts are
// included in portable plan identity. A resume requires exact equality.
type ExternalExecution struct {
	TokenizerRuntime map[string]string                      `json:"tokenizer_runtime,omitempty"`
	Frameworks       map[string]string                      `json:"frameworks,omitempty"`
	Devices          []ExternalDevice                       `json:"devices,omitempty"`
	Profile          string                                 `json:"profile"`
	Launcher         string                                 `json:"launcher"`
	Determinism      string                                 `json:"determinism"`
	Parameters       map[string]any                         `json:"parameters,omitempty"`
	Hosts            []string                               `json:"hosts,omitempty"`
	Batch            ExternalBatch                          `json:"batch"`
	Environments     map[string]ExternalEnvironmentEvidence `json:"environments,omitempty"`
	Launches         []ExternalLaunch                       `json:"launches,omitempty"`
}
type ExternalDevice struct {
	Name        string `json:"name"`
	Kind        string `json:"kind"`
	MemoryBytes uint64 `json:"memory_bytes"`
}

type ExternalBatch struct {
	MicroBatchSequences int64 `json:"micro_batch_sequences"`
	AccumulationSteps   int64 `json:"accumulation_steps"`
}
type ExternalEnvironmentEvidence struct {
	InterpreterSHA256 string            `json:"interpreter_sha256"`
	PlatformTag       string            `json:"platform_tag"`
	Installer         string            `json:"installer"`
	InstallerVersion  string            `json:"installer_version"`
	Wheels            map[string]string `json:"wheels"`
	Kernel            string            `json:"kernel,omitempty"`
	Driver            string            `json:"driver,omitempty"`
	CUDA              string            `json:"cuda,omitempty"`
	Unavailable       []string          `json:"unavailable,omitempty"`
}

// Launch evidence records logical paths only. Operational paths and arbitrary
// environment values must never be copied into this published record.
type ExternalLaunch struct {
	Profile     string            `json:"profile"`
	Launcher    string            `json:"launcher"`
	Argv        []string          `json:"argv"`
	Directory   string            `json:"directory"`
	Environment map[string]string `json:"environment"`
}

func (e ExternalExecution) Validate(worldSize int, batchSize int64) error {
	if e.Profile != "single-process" && e.Profile != "distributed" {
		return fmt.Errorf("unsupported external launch profile")
	}
	capacity, overflow := multiplyInt64(int64(worldSize), e.Batch.MicroBatchSequences, e.Batch.AccumulationSteps)
	if overflow || capacity != batchSize {
		return fmt.Errorf("external batch decomposition does not match batch_size")
	}
	for _, launch := range e.Launches {
		if launch.Directory != "$SOURCE" {
			return fmt.Errorf("external launch cwd must use $SOURCE")
		}
		// Only structural launch tokens are publishable. Runtime input filenames
		// and arbitrary environment strings belong in private operational state.
		for _, arg := range launch.Argv {
			if strings.ContainsAny(arg, "\\\n\r") || strings.Contains(arg, "://") || strings.HasPrefix(arg, "/") || strings.Contains(arg, "=/") || strings.Contains(arg, "=~") || regexp.MustCompile(`(?i)(token|password|secret|credential|authorization)[= ]`).MatchString(arg) {
				return fmt.Errorf("external launch argv contains a private path or URL")
			}
		}
		for key, value := range launch.Environment {
			switch key {
			case "HOME":
				if value != "$HOME" {
					return fmt.Errorf("external launch HOME must be logical")
				}
			case "PATH":
				if value != "$ENV/bin" {
					return fmt.Errorf("external launch PATH must be logical")
				}
			case "WALDO_PROTOCOL":
				if value != "1" {
					return fmt.Errorf("invalid external protocol environment")
				}
			case "LANG", "LC_ALL":
				if value != "C.UTF-8" {
					return fmt.Errorf("invalid external locale environment")
				}
			case "CUDA_VISIBLE_DEVICES":
				if !regexp.MustCompile(`^[A-Za-z0-9,._-]*$`).MatchString(value) {
					return fmt.Errorf("invalid CUDA device selection")
				}
			case "NCCL_IB_DISABLE", "NCCL_DMABUF_ENABLE":
				if value != "0" && value != "1" {
					return fmt.Errorf("invalid NCCL boolean")
				}
			case "NCCL_MIN_NCHANNELS":
				if value != "8" {
					return fmt.Errorf("invalid NCCL channel policy")
				}
			case "NCCL_NET_GDR_LEVEL":
				if !slices.Contains([]string{"LOC", "PIX", "PXB", "PHB", "SYS"}, value) {
					return fmt.Errorf("invalid NCCL GDR level")
				}
			case "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA":
				if !regexp.MustCompile(`^[A-Za-z0-9_=^,.:/-]+$`).MatchString(value) {
					return fmt.Errorf("invalid NCCL device selection")
				}
			case "CUBLAS_WORKSPACE_CONFIG":
				if value != ":4096:8" && value != ":16:8" {
					return fmt.Errorf("invalid CUBLAS configuration")
				}
			case "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE":
				if value != "1" {
					return fmt.Errorf("invalid external Python environment policy")
				}
			default:
				return fmt.Errorf("external launch environment key %q is not publishable", key)
			}
		}
	}
	return nil
}

func (p Parameters) MarshalJSON() ([]byte, error) {
	type plain Parameters
	data, err := json.Marshal(plain(p))
	if err != nil || p.ExternalTrainerParameters == nil {
		return data, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	for key := range builtinTrainerFields {
		delete(fields, key)
	}
	fields["external_trainer_parameters"], err = json.Marshal(p.ExternalTrainerParameters)
	if err != nil {
		return nil, err
	}
	return json.Marshal(fields)
}
func (p ResolvedParameters) MarshalJSON() ([]byte, error) {
	type plain ResolvedParameters
	data, err := json.Marshal(plain(p))
	if err != nil || p.ExternalTrainerParameters == nil {
		return data, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	for key := range builtinTrainerFields {
		delete(fields, key)
	}
	fields["external_trainer_parameters"], err = json.Marshal(p.ExternalTrainerParameters)
	if err != nil {
		return nil, err
	}
	return json.Marshal(fields)
}

// ValidateResolvedExternalParameters rechecks persisted data policy without
// inventing an optimizer, schedule or physical batch topology.
func ValidateResolvedExternalParameters(p ResolvedParameters) error {
	input := Parameters{
		Profile: p.Profile, Epochs: p.Epochs, Steps: p.Steps, BatchSize: p.BatchSize,
		SequenceLength: p.SequenceLength, Seed: p.Seed, DistributionPolicy: p.DistributionPolicy,
		CheckpointEvery: &p.CheckpointEvery, EvaluateEvery: &p.EvaluateEvery,
		ShuffleBufferRecords: &p.Data.ShuffleBufferRecords, ShuffleBufferBytes: &p.Data.ShuffleBufferBytes,
		CorpusWeights: p.Data.CorpusWeights, ArtifactSelection: p.ArtifactSelection,
		ExternalTrainerParameters: p.ExternalTrainerParameters,
	}
	if p.Evaluation == nil {
		return fmt.Errorf("external parameters require resolved evaluation policy")
	}
	input.EvaluationFraction = &p.Evaluation.Fraction
	input.EvaluationSelection = p.Evaluation.Selection
	input.EvaluationMaxRecords = &p.Evaluation.MaxRecords
	input.EvaluationMaxBytes = &p.Evaluation.MaxBytes
	input.EvaluationSeed = p.Evaluation.Seed
	if err := ValidateExternalParameters(input); err != nil {
		return err
	}
	resolved, err := resolveSharedParameters(input, p.Steps, p.RequestedTokens)
	if err != nil {
		return err
	}
	resolved.ExternalTrainerParameters = p.ExternalTrainerParameters
	if !reflect.DeepEqual(resolved, p) {
		return fmt.Errorf("external resolved data parameters are inconsistent")
	}
	if p.RequestedTokens != 0 {
		input.Tokens, input.Steps, input.Epochs = p.RequestedTokens, 0, 0
		steps, _, err := resolveTrainingBudget(input)
		if err != nil || steps != p.Steps {
			return fmt.Errorf("external token budget does not match steps")
		}
	}
	return nil
}

func (p Parameters) MarshalYAML() (any, error) {
	type plain Parameters
	if p.ExternalTrainerParameters == nil {
		return plain(p), nil
	}
	var node yaml.Node
	if err := node.Encode(plain(p)); err != nil {
		return nil, err
	}
	var fields []*yaml.Node
	for i := 0; i+1 < len(node.Content); i += 2 {
		if !builtinTrainerFields[node.Content[i].Value] {
			fields = append(fields, node.Content[i], node.Content[i+1])
		}
	}
	node.Content = fields
	return &node, nil
}

// RedactExternalLaunch converts private operational paths into the only path
// roots permitted in published launch evidence. Unknown environment keys are
// rejected, rather than copied into a public BOM.
func RedactExternalLaunch(launch ExternalLaunch, source, environment, home string) (ExternalLaunch, error) {
	replacements := []struct{ private, logical string }{{environment, "$ENV"}, {source, "$SOURCE"}, {home, "$HOME"}}
	redact := func(value string) string {
		for _, r := range replacements {
			if r.private != "" && (value == r.private || strings.HasPrefix(value, r.private+"/")) {
				return r.logical + strings.TrimPrefix(value, r.private)
			}
		}
		return value
	}
	result := launch
	result.Directory = redact(launch.Directory)
	result.Argv = make([]string, len(launch.Argv))
	for i, arg := range launch.Argv {
		result.Argv[i] = redact(arg)
	}
	result.Environment = make(map[string]string, len(launch.Environment))
	for key, value := range launch.Environment {
		result.Environment[key] = redact(value)
	}
	check := ExternalExecution{Profile: launch.Profile, Batch: ExternalBatch{MicroBatchSequences: 1, AccumulationSteps: 1}, Launches: []ExternalLaunch{result}}
	if err := check.Validate(1, 1); err != nil {
		return ExternalLaunch{}, err
	}
	return result, nil
}
