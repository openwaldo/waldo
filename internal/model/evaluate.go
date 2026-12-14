// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"encoding/json"
	"fmt"
	"os"

	"github.com/openwaldo/waldo/internal/training"
)

// Evaluation measures a model's current weights on a stage's held-out records; it is not a run.
type Evaluation struct {
	Loss            float64                `json:"heldout_loss"`
	Set             training.EvaluationSet `json:"evaluation_set"`
	WeightsSHA256   string                 `json:"weights_sha256"`
	CorpusBOMSHA256 string                 `json:"corpus_bom_sha256"` // the corpus selection scored, as a training run's BOM records it
}

// CheckEvaluation refuses a model Evaluate cannot score before any corpus is planned or downloaded.
func (builder Builder) CheckEvaluation(ctx context.Context, name string, compose Compose) error {
	inspection, err := Inspect(builder.Root, name)
	if err != nil {
		return err
	}
	if compose.Architecture != (Architecture{}) {
		// Compare what the weights are, not how they were trained: a pulled model records no initialization
		// or dropout, and a compose that trains its tokenizer can't name the one the model ended up with.
		declared, recorded := composeModelArchitecture(compose.Architecture), composeModelArchitecture(inspection.Model.Architecture)
		trainsTokenizer := declared.Tokenizer.Training != nil
		var hashes [2]string
		for index, architecture := range []Architecture{declared, recorded} {
			architecture.Initialization, architecture.Dropout = "", 0
			if trainsTokenizer {
				architecture.Tokenizer = Tokenizer{}
			}
			if hashes[index], err = canonicalHash(architecture); err != nil {
				return err
			}
		}
		if hashes[0] != hashes[1] {
			return fmt.Errorf("compose architecture or tokenizer does not match model %q", name)
		}
	}
	if inspection.Model.Kind == ExternalModelKind {
		if compose.Trainer == nil || compose.Trainer.Source != inspection.Plan.Trainer.Source {
			return fmt.Errorf("evaluation requires the same external trainer source")
		}
		return builder.CheckExternalCompose(ctx, compose)
	}
	_, _, _, err = builder.evaluationBackend(ctx, name, inspection, compose.Stages[0].Objective)
	return err
}

// evaluationBackend resolves the single-process backend that scores the model's current weights.
func (builder Builder) evaluationBackend(ctx context.Context, name string, inspection Inspection, objective string) (training.Selection, []byte, *training.Initialization, error) {
	architectureJSON, err := json.Marshal(inspection.Model.Architecture)
	if err != nil {
		return training.Selection{}, nil, nil, err
	}
	resolver := builder.Resolver
	if resolver == nil {
		resolver = builtinResolver()
	}
	selection, err := resolver.Resolve(ctx, training.ResolveRequest{
		ArchitectureSHA256: inspection.Model.ArchitectureSHA256, Architecture: architectureJSON,
		Objectives: []string{objective}, ApproximateParameters: inspection.Model.Forecast.ApproximateParameters,
	})
	if err != nil {
		return training.Selection{}, nil, nil, fmt.Errorf("resolve evaluation backend: %w", err)
	}
	if err := validateSelection(selection, []string{objective}); err != nil {
		return training.Selection{}, nil, nil, err
	}
	if selection.Execution.Backend.Name == training.BackendTorchTitan {
		return training.Selection{}, nil, nil, fmt.Errorf("evaluation runs on MLX or PyTorch; set model.backend to pytorch to score on this host")
	}
	if selection.Execution.WorldSize > 1 {
		return training.Selection{}, nil, nil, fmt.Errorf("evaluation runs on a single process; %s selected %d", selection.Execution.Backend.Name, selection.Execution.WorldSize)
	}
	selection.Execution.Parallelism.DataPlane = training.DataPlaneLocal
	initialization, err := resolveInitialization(inspection)
	if err != nil {
		return training.Selection{}, nil, nil, err
	}
	if initialization == nil {
		return training.Selection{}, nil, nil, fmt.Errorf("model %q has no weights to evaluate", name)
	}
	if selection.Execution.Backend.Name == training.BackendFake {
		return training.Selection{}, nil, nil, fmt.Errorf("backend %s only simulates; evaluation needs real weights scored by a real backend", selection.Execution.Backend.Name)
	}
	return selection, architectureJSON, initialization, nil
}

// Evaluate scores current weights on the held-out records Train would select, without training.
func (builder Builder) Evaluate(ctx context.Context, name string, prepared PreparedStage) (Evaluation, error) {
	inspection, err := Inspect(builder.Root, name)
	if err != nil {
		return Evaluation{}, err
	}
	if inspection.Model.Kind == ExternalModelKind {
		return builder.evaluateExternal(ctx, inspection, prepared)
	}
	stage := stageWithInteraction(prepared.Stage, inspection.Model.Interaction)
	prepared, err = PrepareStage(stage, prepared.BOM, prepared.Inputs)
	if err != nil {
		return Evaluation{}, err
	}
	if err := validateStage(stage, inspection.Model.Architecture); err != nil {
		return Evaluation{}, err
	}
	if err := prepared.BOM.Validate(); err != nil {
		return Evaluation{}, fmt.Errorf("stage %s corpus OpenWALDO BOM: %w", stage.Name, err)
	}
	if len(prepared.Inputs) == 0 {
		return Evaluation{}, fmt.Errorf("stage %s has no verified shard inputs", stage.Name)
	}
	parameters, err := stage.ResolvePlanningParameters()
	if err != nil {
		return Evaluation{}, fmt.Errorf("stage %s training profile: %w", stage.Name, err)
	}
	if parameters.Data.Order == "corpus-weighted-shuffle-v1" {
		if parameters.Data.CorpusWeights, err = resolveCorpusWeights(parameters.Data.CorpusWeights, prepared.BOM.Paths); err != nil {
			return Evaluation{}, fmt.Errorf("stage %s %w", stage.Name, err)
		}
	}
	tokenizer, codec, err := inspection.Model.Architecture.ResolveTokenizer()
	if err != nil {
		return Evaluation{}, fmt.Errorf("stage %s tokenizer: %w", stage.Name, err)
	}
	conversation := training.ConversationTransform{}
	if stage.Conversation != nil {
		conversation = *stage.Conversation
	}
	bomHash, err := hashJSON(prepared.BOM)
	if err != nil {
		return Evaluation{}, err
	}
	// The same identity Train caches its held-out selection under, so either can reuse the other's.
	selectionIdentity, err := hashJSON(stageSelectionIdentity{
		Schema: 1, ArchitectureSHA256: inspection.Model.ArchitectureSHA256, CorpusBOMSHA256: bomHash,
		Objective: stage.Objective, Conversation: conversation, Seed: parameters.EvaluationSeed(), Evaluation: parameters.Evaluation,
	})
	if err != nil {
		return Evaluation{}, err
	}
	var partition training.RecordPartition
	if cached, ok, loadErr := builder.loadStageSelection(selectionIdentity); loadErr != nil {
		return Evaluation{}, fmt.Errorf("stage %s cached evaluation selection: %w", stage.Name, loadErr)
	} else if ok {
		partition, err = training.NewRecordPartitionFromPreflight(ctx, prepared.Inputs, parameters, codec, stage.Objective, conversation, cached)
	} else {
		builder.report(Progress{Phase: "evaluate", Stage: stage.Name, Message: fmt.Sprintf("selecting deterministic held-out records across %d shards", len(prepared.Inputs))})
		partition, err = training.NewRecordPartitionContextWithTransform(ctx, prepared.Inputs, parameters, codec, stage.Objective, conversation, nil)
		if err == nil {
			err = builder.storeStageSelection(partition.Preflight(selectionIdentity, parameters, false))
		}
	}
	if err != nil {
		return Evaluation{}, fmt.Errorf("stage %s held-out evaluation partition: %w", stage.Name, err)
	}
	if partition.Evaluation.Records == 0 {
		return Evaluation{}, fmt.Errorf("stage %s selects no held-out records to evaluate", stage.Name)
	}
	records, err := partition.TrainingRecords()
	if err != nil {
		return Evaluation{}, fmt.Errorf("stage %s record stream: %w", stage.Name, err)
	}
	selection, architectureJSON, initialization, err := builder.evaluationBackend(ctx, name, inspection, stage.Objective)
	if err != nil {
		return Evaluation{}, err
	}
	scratch, err := os.MkdirTemp("", "waldo-evaluate-*")
	if err != nil {
		return Evaluation{}, err
	}
	defer os.RemoveAll(scratch)
	builder.report(Progress{Phase: "evaluate", Stage: stage.Name, Message: fmt.Sprintf("scoring %s on %d held-out records with %s", name, partition.Evaluation.Records, selection.Execution.Backend.Name)})
	observation, err := selection.Backend.Run(ctx, training.Request{
		RunID: "evaluate", Stage: stage.Name, Objective: stage.Objective, Conversation: conversation,
		ArchitectureSHA256: inspection.Model.ArchitectureSHA256, Architecture: architectureJSON, Tokenizer: tokenizer,
		BOM: prepared.BOM, Inputs: prepared.Inputs, Parameters: parameters, Parallelism: selection.Execution.Parallelism,
		Records: records, EvaluationRecords: partition.EvaluationRecords(), EvaluationSet: partition.Evaluation,
		Initialization: initialization, ArtifactDirectory: scratch, ArtifactPrefix: "artifacts", EvaluateOnly: true,
	})
	if err != nil {
		return Evaluation{}, err
	}
	if err := validateEvaluationObservation(observation); err != nil {
		return Evaluation{}, fmt.Errorf("evaluation of %s %w", name, err)
	}
	return Evaluation{Loss: observation.Evaluations[0].Metrics["heldout_loss"], Set: partition.Evaluation, WeightsSHA256: initialization.Artifact.SHA256, CorpusBOMSHA256: bomHash}, nil
}
