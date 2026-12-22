// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/trainerapp"
	"github.com/openwaldo/waldo/internal/training"
)

const ExternalMultiNodePlanKind = "openwaldo-external-multinode-plan"

// ExternalNodePlan is a private launcher handoff, not a second durable BOM.
// Source/data identities come from the native plan and run BOM.
type ExternalNodePlan struct {
	Compose             Compose                         `json:"compose"`
	Plan                Plan                            `json:"plan"`
	BOM                 RunBOM                          `json:"bom"`
	Begin               trainerapp.Begin                `json:"begin"`
	ExecutionConfig     trainerapp.ExecutionConfig      `json:"execution_config"`
	CheckpointIdentity  trainerapp.CheckpointIdentity   `json:"checkpoint_identity"`
	CheckpointDirectory string                          `json:"checkpoint_directory"`
	Checkpoint          *trainerapp.CheckpointReference `json:"checkpoint,omitempty"`
	Python              string                          `json:"python"`
}

func externalLauncher(profile string) string {
	if profile == "distributed" {
		return "torchrun"
	}
	return "python"
}

// InspectExternalHost shares acquisition and launch isolation with training.
func (b Builder) InspectExternalHost(ctx context.Context, c Compose, scratch string) (training.TorchTitanHost, error) {
	// A readiness probe is one Python process, independent of requested world size.
	b.External.Profile = "distributed"
	b.External.World = applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
	s, err := b.openExternal(ctx, c, scratch)
	if err != nil {
		return training.TorchTitanHost{}, err
	}
	defer s.close()
	r := s.request
	r.Command = "resolve"
	e, err := applaunch.Prepare(r)
	if err != nil {
		return training.TorchTitanHost{}, err
	}
	return training.InspectExternalDistributedHost(ctx, e.Argv[0], e.Directory, e.Environment)
}

// RunExternalSecondary prepares from a resolved BOM, verifies the primary pins,
// then acknowledges readiness through the existing hostfile stage handshake.
func (b Builder) RunExternalSecondary(ctx context.Context, node ExternalNodePlan, inputs []training.Input, scratch string, ready func() error) error {
	if node.BOM.Kind != ExternalBOMKind || node.Plan.Kind != ExternalPlanKind || node.Compose.Trainer == nil {
		return fmt.Errorf("invalid external secondary pins")
	}
	if err := validateExternalPlan(node.Plan); err != nil {
		return err
	}
	hash, err := hashJSON(node.BOM)
	if err != nil || hash != node.CheckpointIdentity.RunBOMSHA256 {
		return fmt.Errorf("secondary run BOM hash mismatch")
	}
	s, err := b.openExternal(ctx, node.Compose, scratch)
	if err != nil {
		return err
	}
	defer s.close()
	pin := ApplicationSourcePin{Source: s.source.Source, Tree: s.source.Tree, ManifestSHA256: s.source.ManifestSHA256}
	if !sameExternalJSON(pin, node.Plan.Trainer) || !sameExternalJSON(s.environment.Identity, node.Plan.Environment) || !sameExternalJSON(s.tokenizerIdentity, node.Plan.Tokenizer) {
		return fmt.Errorf("secondary application identity mismatch")
	}
	var stage Stage
	for _, v := range node.Compose.Stages {
		if v.Name == node.BOM.Stage {
			stage = stageWithInteraction(v, node.Compose.Interaction)
		}
	}
	if stage.Name == "" {
		return fmt.Errorf("secondary stage missing from compose")
	}
	p, err := s.prepare(ctx, PreparedStage{Stage: stage, BOM: node.BOM.CorpusBOM, Inputs: inputs})
	if err != nil {
		return err
	}
	resolved, err := s.client.Resolve(ctx, node.Compose.Architecture.External.Values, node.BOM.Parameters.ExternalTrainerParameters, externalData(p.parameters), trainerapp.World{World: s.request.World})
	if err != nil {
		return err
	}
	p.parameters.ExternalTrainerParameters = resolved.Parameters
	corpusHash, _ := hashJSON(node.BOM.CorpusBOM)
	if corpusHash != node.BOM.CorpusBOMSHA256 || !sameExternalJSON(p.parameters, node.BOM.Parameters) || !sameExternalJSON(p.partition.Evaluation, node.BOM.EvaluationSet) || resolved.ParametersSHA256 != node.BOM.ExternalTrainerParametersSHA256 || !sameExternalJSON(resolved.Batch, node.Begin.Batch) {
		return fmt.Errorf("secondary resolved data/parameters mismatch")
	}
	planHash, _ := hashJSON(node.Plan)
	trainerHash, _ := hashJSON(node.Plan.Trainer)
	tokenHash, _ := hashJSON(s.tokenizer)
	envHash, _ := hashJSON(s.environment.Identity)
	wireBegin := node.Begin
	if planHash != node.BOM.ModelID || wireBegin.ModelID != node.BOM.ModelID || wireBegin.RunID != node.BOM.ID || wireBegin.Stage != node.BOM.Stage || wireBegin.Objective != node.BOM.Objective || wireBegin.ArchitectureSHA256 != node.Plan.ArchitectureSHA256 || !sameExternalJSON(wireBegin.Architecture, node.Plan.Architecture.External.Values) || !sameExternalJSON(wireBegin.Data, externalData(p.parameters)) || !sameExternalJSON(wireBegin.EvaluationSet, p.partition.Evaluation) || !sameExternalJSON(wireBegin.Tokenizer, s.tokenizer) || wireBegin.ParametersSHA256 != resolved.ParametersSHA256 || !sameExternalJSON(wireBegin.Parameters, resolved.Parameters) || node.CheckpointIdentity.TrainerSHA256 != trainerHash || node.CheckpointIdentity.TokenizerSHA256 != tokenHash || node.CheckpointIdentity.EnvironmentSHA256 != envHash {
		return fmt.Errorf("secondary begin differs from immutable pins")
	}
	var expectedInitialization *training.WorkerInitialization
	if v := node.BOM.Initialization; v != nil {
		expectedInitialization = &training.WorkerInitialization{SourceType: v.SourceType, SourceID: v.SourceID, SourceRunID: v.SourceRunID, Artifact: v.Artifact}
	}
	var actualInitialization *training.WorkerInitialization
	if v := wireBegin.Initialization; v != nil {
		copied := *v
		copied.Path = ""
		actualInitialization = &copied
	}
	if !sameExternalJSON(expectedInitialization, actualInitialization) {
		return fmt.Errorf("secondary initialization differs from run BOM")
	}
	if node.BOM.Execution.External == nil || wireBegin.Determinism != node.BOM.Execution.External.Determinism || node.ExecutionConfig.Profile != s.request.Profile || node.ExecutionConfig.Launcher != externalLauncher(s.request.Profile) {
		return fmt.Errorf("secondary execution policy differs from run BOM")
	}
	begin := node.Begin
	begin.ExecutionConfig = node.ExecutionConfig
	begin.CheckpointIdentity = node.CheckpointIdentity
	begin.CheckpointDirectory = node.CheckpointDirectory
	local := node.ExecutionConfig
	local.TrainerEnvironment = s.environment.Run.ExternalEnvironmentEvidence
	if s.tokenizerRequest != nil {
		local.TokenizerEnvironment = s.tokenizerRequest.Environment.Run.ExternalEnvironmentEvidence
	}
	if err := trainerapp.CheckExecution(node.ExecutionConfig, local); err != nil {
		return err
	}
	if node.Checkpoint != nil {
		begin.Resume, err = trainerapp.LoadCheckpoint(begin, *node.Checkpoint)
		if err != nil {
			return err
		}
	}
	begin.World = s.request.World
	begin.Paths = trainerapp.Paths{Artifacts: filepath.Join(scratch, "artifacts"), Checkpoints: filepath.Join(scratch, "checkpoints"), Scratch: scratch}
	// Keep secondary ledgers outside application HOME as on the primary.
	if node.Checkpoint == nil {
		begin.CheckpointDirectory = scratch + "-bundles"
	}
	defer os.RemoveAll(scratch + "-bundles")
	for _, path := range []string{begin.Paths.Artifacts, begin.Paths.Checkpoints, begin.CheckpointDirectory} {
		if err = os.MkdirAll(path, 0700); err != nil {
			return err
		}
	}
	if begin.Initialization != nil {
		if err := VerifyArtifactFile(begin.Initialization.Path, begin.Initialization.Artifact); err != nil {
			return err
		}
	}
	raw, err := p.partition.TrainingRecords()
	if err != nil {
		return err
	}
	tokens, err := training.NewTokenizedRecordSource(raw, s.codec, stage.Objective, node.BOM.Conversation)
	if err != nil {
		return err
	}
	step := int64(0)
	if begin.Resume != nil {
		step = begin.Resume.Step
	}
	source, err := training.CachedPreparedSequenceSource(tokens, begin.Data, s.tokenizer, step, b.PreparedCacheDirectory, hash, hash, b.PreparedCacheMaxBytes)
	if err != nil {
		return err
	}
	if err = ready(); err != nil {
		return err
	}
	_, err = s.client.Train(ctx, begin, p.evaluations, source, nil)
	return err
}

// ExternalLaunchEvidence records the allowlist and logical argv of a node before
// the primary writes its immutable run BOM. It executes no trainer commands.
func (b Builder) ExternalLaunchEvidence(ctx context.Context, c Compose, scratch string) ([]training.ExternalLaunch, error) {
	s, err := b.openExternal(ctx, c, scratch)
	if err != nil {
		return nil, err
	}
	defer s.close()
	e, err := externalExecution(s, trainerapp.Resolved{})
	if err != nil {
		return nil, err
	}
	return e.External.Launches, nil
}
