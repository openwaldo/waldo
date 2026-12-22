// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

// Frozen reader shapes from aff417b (upstream c07ed8a record contracts).
// Do not extend these when adding new persistent fields: these types prove
// old-reader refusal and byte-for-byte native record compatibility.
import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/training"
	"gopkg.in/yaml.v3"
)

type legacyCompose struct {
	Kind         string             `json:"kind" yaml:"kind"`
	Schema       int                `json:"schema" yaml:"schema"`
	Base         *ComposeBase       `json:"base,omitempty" yaml:"base,omitempty"`
	Architecture legacyArchitecture `json:"architecture" yaml:"architecture"`
	Interaction  Interaction        `json:"interaction,omitzero" yaml:"interaction,omitempty"`
	Stages       []legacyStage      `json:"stages" yaml:"stages"`
	// Join is read only by `waldo model join`, which runs this compose as a
	// distributed run; every other command ignores it, and it is no part of the
	// compose's identity.
	Join *RawYAML `json:"-" yaml:"join,omitempty"`
}

type legacyArchitecture struct {
	Family           string    `json:"family" yaml:"family"`
	ContextTokens    uint64    `json:"context_tokens" yaml:"context_tokens"`
	VocabularySize   uint64    `json:"vocabulary_size" yaml:"vocabulary_size"`
	HiddenSize       uint64    `json:"hidden_size" yaml:"hidden_size"`
	IntermediateSize uint64    `json:"intermediate_size" yaml:"intermediate_size"`
	Layers           uint64    `json:"layers" yaml:"layers"`
	AttentionHeads   uint64    `json:"attention_heads" yaml:"attention_heads"`
	KeyValueHeads    uint64    `json:"key_value_heads" yaml:"key_value_heads"`
	Dropout          float64   `json:"dropout,omitempty" yaml:"dropout,omitempty"`
	TieEmbeddings    bool      `json:"tie_embeddings" yaml:"tie_embeddings"`
	QKNormalization  bool      `json:"qk_normalization,omitempty" yaml:"qk_normalization,omitempty"`
	Initialization   string    `json:"initialization,omitempty" yaml:"initialization,omitempty"`
	ParameterDType   string    `json:"parameter_dtype" yaml:"parameter_dtype"`
	Tokenizer        Tokenizer `json:"tokenizer" yaml:"tokenizer"`
}

type legacyStage struct {
	Name         string                          `json:"name" yaml:"name"`
	Type         string                          `json:"type" yaml:"type"`
	Objective    string                          `json:"objective" yaml:"objective"`
	Conversation *training.ConversationTransform `json:"conversation,omitempty" yaml:"conversation,omitempty"`
	Filter       *corpus.RecordFilter            `json:"filter,omitempty" yaml:"filter,omitempty"`
	Corpora      []CorpusSelection               `json:"corpora" yaml:"corpora"`
	Parameters   legacyParameters                `json:"parameters" yaml:"parameters"`
}

type legacyPlan struct {
	Kind               string               `json:"kind"`
	Schema             int                  `json:"schema"`
	Name               string               `json:"name"`
	ArchitectureSHA256 string               `json:"architecture_sha256"`
	Architecture       legacyArchitecture   `json:"architecture"`
	Interaction        Interaction          `json:"interaction,omitzero"`
	Forecast           ArchitectureForecast `json:"forecast"`
	Stages             []legacyPlannedStage `json:"stages,omitempty"`
	OriginBOMSHA256    string               `json:"origin_bom_sha256,omitempty"`
	Parent             *ModelParent         `json:"parent,omitempty"`
}

type legacyPlannedStage struct {
	Name            string           `json:"name"`
	Type            string           `json:"type"`
	Objective       string           `json:"objective"`
	CorpusBOMSHA256 string           `json:"corpus_bom_sha256"`
	Files           int              `json:"files"`
	Docs            int64            `json:"docs"`
	Tokens          int64            `json:"tokens"`
	Bytes           int64            `json:"bytes"`
	Parameters      legacyParameters `json:"parameters"`
	PlannedTokens   int64            `json:"planned_token_capacity"`
}

type legacyModelRecord struct {
	Kind               string               `json:"kind"`
	Schema             int                  `json:"schema"`
	ID                 string               `json:"id"`
	Name               string               `json:"name"`
	PlanSHA256         string               `json:"plan_sha256"`
	ArchitectureSHA256 string               `json:"architecture_sha256"`
	Architecture       legacyArchitecture   `json:"architecture"`
	Interaction        Interaction          `json:"interaction,omitzero"`
	Forecast           ArchitectureForecast `json:"forecast"`
	Created            string               `json:"created"`
	Updated            string               `json:"updated"`
	Runs               []RunPin             `json:"runs"`
	OriginBOMSHA256    string               `json:"origin_bom_sha256,omitempty"`
	OriginArtifacts    []OriginArtifact     `json:"origin_artifacts,omitempty"`
	Parent             *ModelParent         `json:"parent,omitempty"`
}

type legacyRunBOM struct {
	Kind               string                         `json:"kind"`
	Schema             int                            `json:"schema"`
	Subject            string                         `json:"subject"`
	ID                 string                         `json:"id"`
	ModelID            string                         `json:"model_id"`
	Stage              string                         `json:"stage"`
	StageType          string                         `json:"stage_type"`
	Ordinal            int                            `json:"ordinal"`
	Objective          string                         `json:"objective"`
	Conversation       training.ConversationTransform `json:"conversation,omitzero"`
	Execution          legacyExecution                `json:"execution"`
	ArchitectureSHA256 string                         `json:"architecture_sha256"`
	CorpusBOMSHA256    string                         `json:"corpus_bom_sha256"`
	CorpusBOM          corpus.BOM                     `json:"corpus_bom"`
	Parameters         legacyResolvedParameters       `json:"parameters"`
	EvaluationSet      *training.EvaluationSet        `json:"evaluation_set,omitempty"`
	Preflight          *training.Artifact             `json:"preflight,omitempty"`
	Initialization     *training.Initialization       `json:"initialization,omitempty"`
	DistributionReview *corpus.DistributionReview     `json:"distribution_review,omitempty"`
}

type legacyModelBOM struct {
	Kind                string          `json:"kind"`
	Schema              int             `json:"schema"`
	Subject             string          `json:"subject"`
	ModelID             string          `json:"model_id"`
	Name                string          `json:"name"`
	PlanSHA256          string          `json:"plan_sha256"`
	ArchitectureSHA256  string          `json:"architecture_sha256"`
	Interaction         Interaction     `json:"interaction,omitzero"`
	PathBase            string          `json:"path_base"`
	CurrentRunID        string          `json:"current_run_id,omitempty"`
	CurrentOriginSHA256 string          `json:"current_origin_sha256,omitempty"`
	Origin              *ModelBOMOrigin `json:"origin,omitempty"`
	Parent              *ModelParent    `json:"parent,omitempty"`
	Runs                []ModelBOMRun   `json:"runs"`
	Generated           string          `json:"generated"`
}

type legacyParameters struct {
	Profile                 string            `json:"profile,omitempty" yaml:"profile,omitempty"`
	Parallelism             string            `json:"parallelism,omitempty" yaml:"parallelism,omitempty"`
	Epochs                  int64             `json:"epochs,omitempty" yaml:"epochs,omitempty"`
	Tokens                  int64             `json:"tokens,omitempty" yaml:"tokens,omitempty"`
	Steps                   int64             `json:"steps,omitempty" yaml:"steps,omitempty"`
	BatchSize               int64             `json:"batch_size" yaml:"batch_size"`
	GradientAccumulation    int64             `json:"gradient_accumulation_steps,omitempty" yaml:"gradient_accumulation_steps,omitempty"`
	ComputePrecision        string            `json:"compute_precision,omitempty" yaml:"compute_precision,omitempty"`
	ActivationCheckpointing bool              `json:"activation_checkpointing,omitempty" yaml:"activation_checkpointing,omitempty"`
	Compile                 bool              `json:"compile,omitempty" yaml:"compile,omitempty"`
	DistributionPolicy      string            `json:"distribution_policy,omitempty" yaml:"distribution_policy,omitempty"`
	SequenceLength          int64             `json:"sequence_length" yaml:"sequence_length"`
	LearningRate            float64           `json:"learning_rate" yaml:"learning_rate"`
	Optimizer               string            `json:"optimizer,omitempty" yaml:"optimizer,omitempty"`
	Schedule                string            `json:"schedule,omitempty" yaml:"schedule,omitempty"`
	Seed                    uint64            `json:"seed" yaml:"seed"`
	WeightDecay             *float64          `json:"weight_decay,omitempty" yaml:"weight_decay,omitempty"`
	WarmupSteps             *int64            `json:"warmup_steps,omitempty" yaml:"warmup_steps,omitempty"`
	WarmdownSteps           *int64            `json:"warmdown_steps,omitempty" yaml:"warmdown_steps,omitempty"`
	MinimumRateRatio        *float64          `json:"minimum_learning_rate_ratio,omitempty" yaml:"minimum_learning_rate_ratio,omitempty"`
	CheckpointEvery         *int64            `json:"checkpoint_every,omitempty" yaml:"checkpoint_every,omitempty"`
	EvaluateEvery           *int64            `json:"evaluate_every,omitempty" yaml:"evaluate_every,omitempty"`
	ShuffleBufferRecords    *int              `json:"shuffle_buffer_records,omitempty" yaml:"shuffle_buffer_records,omitempty"`
	ShuffleBufferBytes      *int64            `json:"shuffle_buffer_bytes,omitempty" yaml:"shuffle_buffer_bytes,omitempty"`
	CorpusWeights           map[string]uint64 `json:"corpus_weights,omitempty" yaml:"corpus_weights,omitempty"`
	EvaluationFraction      *float64          `json:"evaluation_fraction,omitempty" yaml:"evaluation_fraction,omitempty"`
	EvaluationSelection     string            `json:"evaluation_selection,omitempty" yaml:"evaluation_selection,omitempty"`
	EvaluationMaxRecords    *int              `json:"evaluation_max_records,omitempty" yaml:"evaluation_max_records,omitempty"`
	EvaluationMaxBytes      *int64            `json:"evaluation_max_bytes,omitempty" yaml:"evaluation_max_bytes,omitempty"`
	EvaluationSeed          *uint64           `json:"evaluation_seed,omitempty" yaml:"evaluation_seed,omitempty"`
	ArtifactSelection       string            `json:"artifact_selection,omitempty" yaml:"artifact_selection,omitempty"`
}

type legacyResolvedParameters struct {
	Profile                 string                     `json:"profile"`
	ProfileSchema           int                        `json:"profile_schema"`
	Epochs                  int64                      `json:"epochs,omitempty"`
	RequestedTokens         int64                      `json:"requested_tokens,omitempty"`
	Steps                   int64                      `json:"steps"`
	BatchSize               int64                      `json:"batch_size"`
	GradientAccumulation    int64                      `json:"gradient_accumulation_steps,omitempty"`
	ComputePrecision        string                     `json:"compute_precision,omitempty"`
	ActivationCheckpointing bool                       `json:"activation_checkpointing,omitempty"`
	Compile                 bool                       `json:"compile,omitempty"`
	DistributionPolicy      string                     `json:"distribution_policy,omitempty"`
	SequenceLength          int64                      `json:"sequence_length"`
	LearningRate            float64                    `json:"learning_rate"`
	Seed                    uint64                     `json:"seed"`
	Optimizer               training.Optimizer         `json:"optimizer"`
	Schedule                training.Schedule          `json:"schedule"`
	Data                    training.DataPlan          `json:"data"`
	Evaluation              *training.EvaluationPolicy `json:"evaluation,omitempty"`
	CheckpointEvery         int64                      `json:"checkpoint_every"`
	EvaluateEvery           int64                      `json:"evaluate_every"`
	PlannedTokenCapacity    int64                      `json:"planned_token_capacity"`
	// ArtifactSelection "final" publishes the last weights; empty publishes the lowest held-out checkpoint.
	ArtifactSelection string `json:"artifact_selection,omitempty"`
}

type legacyExecution struct {
	Backend      training.Identity      `json:"backend"`
	Framework    string                 `json:"framework"`
	Runtime      string                 `json:"runtime"`
	Host         training.Host          `json:"host"`
	Accelerators []training.Accelerator `json:"accelerators,omitempty"`
	Nodes        int                    `json:"nodes"`
	WorldSize    int                    `json:"world_size"`
	Parallelism  training.Parallelism   `json:"parallelism,omitzero"`
}

func TestOlderReadersRefuseExternalRecords(t *testing.T) {
	c, err := loadExternalFixture(t, externalComposeFixture)
	if err != nil {
		t.Fatal(err)
	}
	for _, format := range []string{"json", "yaml"} {
		t.Run(format, func(t *testing.T) {
			var old legacyCompose
			if format == "json" {
				data, _ := json.Marshal(c)
				d := json.NewDecoder(bytes.NewReader(data))
				d.DisallowUnknownFields()
				err = d.Decode(&old)
			} else {
				d := yaml.NewDecoder(strings.NewReader(externalComposeFixture))
				d.KnownFields(true)
				err = d.Decode(&old)
			}
			if err == nil {
				t.Fatal("old strict compose reader accepted trainer")
			}
		})
	}
	inspection := externalRecordFixture(t, t.TempDir(), "external", nil)
	data, _ := json.Marshal(inspection.Model)
	var oldModel legacyModelRecord
	if err := json.Unmarshal(data, &oldModel); err != nil {
		t.Fatal(err)
	}
	if oldModel.Kind == "waldo-model" {
		t.Fatal("old Inspect would accept external model kind")
	}
	data, _ = json.Marshal(inspection.Plan)
	var oldPlan legacyPlan
	if err := json.Unmarshal(data, &oldPlan); err != nil {
		t.Fatal(err)
	}
	if oldPlan.Kind == "waldo-model-plan" {
		t.Fatal("old Inspect would accept external plan kind")
	}
	if digest, _ := hashJSON(oldPlan); digest == inspection.Model.PlanSHA256 {
		t.Fatal("old plan projection retained identity")
	}
	data, _ = json.Marshal(inspection.BOM)
	var oldBOM legacyModelBOM
	if err := json.Unmarshal(data, &oldBOM); err != nil {
		t.Fatal(err)
	}
	if oldBOM.Kind == "openwaldo-bom" {
		t.Fatal("old Inspect would accept external BOM kind")
	}
	// The old exported-provenance importer did not check kind. It rehashed its
	// typed native projection (pull.go at aff417b); this must still refuse.
	data, _ = json.Marshal(inspection.RunBOMs[0])
	var oldRun legacyRunBOM
	if err := json.Unmarshal(data, &oldRun); err != nil {
		t.Fatal(err)
	}
	if digest, _ := hashJSON(oldRun); digest == inspection.Model.Runs[0].BOMSHA256 {
		t.Fatal("old provenance importer would accept a partial external run")
	}
}

func TestNativeRecordsRemainByteIdenticalToOlderReaders(t *testing.T) {
	i := trainTwice(t, lineageBuilder(t.TempDir()), "native")
	c := Compose{Kind: "waldo-model-compose", Schema: 1, Architecture: lineageArchitecture(), Stages: []Stage{lineageStage("pretrain")}}
	for _, pair := range []struct{ value, target any }{
		{c, &legacyCompose{}}, {i.Plan, &legacyPlan{}}, {i.Model, &legacyModelRecord{}},
		{i.BOM, &legacyModelBOM{}}, {i.RunBOMs[0], &legacyRunBOM{}}, {i.RunBOMs[1], &legacyRunBOM{}},
	} {
		data, err := json.Marshal(pair.value)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, pair.target); err != nil {
			t.Fatal(err)
		}
		old, err := json.Marshal(pair.target)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(data, old) {
			t.Fatalf("native %T changed canonical bytes\n%s\n%s", pair.value, data, old)
		}
	}
}
