// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"

	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/model/tokenizerapp"
	"github.com/openwaldo/waldo/internal/model/trainerapp"
	"github.com/openwaldo/waldo/internal/training"
)

// ExternalOptions contains local acquisition policy. It never enters identity.
type ExternalOptions struct {
	Profile       string
	World         applaunch.World
	NCCLInterface string
	NCCLHCA       string
	NCCLGDRLevel  string
	Hosts         []string
	Cache         string
	Python        string
	// ResolveSource and EnsureEnvironment permit offline embeddings and fixtures.
	ResolveSource     func(context.Context, string, application.Source, string, string) (application.ResolvedSource, error)
	EnsureEnvironment func(context.Context, application.ResolvedSource, string, string, string) (pythonenv.Result, error)
}
type ExternalProgress struct {
	Checkpoints []trainerapp.CheckpointReference `json:"checkpoints"`
	Evaluations []trainerapp.Evaluation          `json:"evaluations"`
}
type externalSession struct {
	source            application.ResolvedSource
	environment       pythonenv.Result
	client            *trainerapp.Client
	request           applaunch.Request
	tokenizer         training.TokenizerSpec
	codec             training.TokenCodec
	tokenizerIdentity *TokenizerIdentity
	tokenizerRequest  *applaunch.Request
}

func (b Builder) externalSource(ctx context.Context, c Compose) (application.ResolvedSource, error) {
	cache := b.External.Cache
	if cache == "" {
		cache = filepath.Join(b.Root, ".applications")
	}
	resolve := b.External.ResolveSource
	if resolve == nil {
		resolve = application.ResolveSource
	}
	source, err := resolve(ctx, filepath.Join(cache, "sources"), c.Trainer.Source, "waldo-trainer", c.Trainer.Environment)
	if err != nil {
		return source, err
	}
	a, err := source.LoadSchema(source.Manifest.Schemas.Architecture, true)
	if err != nil {
		return source, err
	}
	if err = a.Validate(c.Architecture.External.Values); err != nil {
		return source, fmt.Errorf("trainer architecture: %w", err)
	}
	p, err := source.LoadSchema(source.Manifest.Schemas.Parameters, false)
	if err != nil {
		return source, err
	}
	for _, stage := range c.Stages {
		if err = p.Validate(stage.Parameters.ExternalTrainerParameters); err != nil {
			return source, fmt.Errorf("stage %s external_trainer_parameters: %w", stage.Name, err)
		}
	}
	return source, nil
}
func (b Builder) openExternal(ctx context.Context, c Compose, scratch string) (externalSession, error) {
	var out externalSession
	source, err := b.externalSource(ctx, c)
	if err != nil {
		return out, err
	}
	cache := b.External.Cache
	if cache == "" {
		cache = filepath.Join(b.Root, ".applications")
	}
	python := b.External.Python
	if python == "" {
		python = os.Getenv("WALDO_APPLICATION_PYTHON")
	}
	if python == "" {
		python = "python3"
	}
	ensure := b.External.EnsureEnvironment
	if ensure == nil {
		ensure = func(ctx context.Context, s application.ResolvedSource, n, p, c string) (pythonenv.Result, error) {
			return s.EnsureEnvironment(ctx, n, p, c)
		}
	}
	environment, err := ensure(ctx, source, c.Trainer.Environment, python, filepath.Join(cache, "environments"))
	if err != nil {
		return out, err
	}
	if err = os.MkdirAll(scratch, 0700); err != nil {
		return out, err
	}
	profile, world := b.External.Profile, b.External.World
	if profile == "" {
		profile = "single-process"
	}
	if world == (applaunch.World{}) {
		world = applaunch.World{Nodes: 1, WorldSize: 1, ProcessesPerNode: 1}
	}
	request := applaunch.Request{Source: source, Environment: environment, Scratch: scratch, Profile: profile, World: world, NCCLInterface: b.External.NCCLInterface, NCCLHCA: b.External.NCCLHCA, NCCLGDRLevel: b.External.NCCLGDRLevel}
	var objectives []string
	for _, s := range c.Stages {
		objectives = append(objectives, s.Objective)
	}
	client, err := trainerapp.Open(ctx, request, objectives)
	if err != nil {
		return out, err
	}
	out = externalSession{source: source, environment: environment, client: client, request: request}
	if c.Tokenizer != nil {
		ts, e := b.externalTokenizerSource(ctx, c)
		if e != nil {
			return out, e
		}
		te := environment
		tr := request
		// The coordinator tokenizes before rank partitioning. The codec is one
		// local service, even when the trainer uses a distributed world.
		tr.Profile = "single-process"
		tr.World = applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
		tr.Source = ts
		tr.SharedEnvironment = &source
		var identityEnvironment *ApplicationEnvironment
		if c.Tokenizer.Environment != "" {
			te, e = ensure(ctx, ts, c.Tokenizer.Environment, python, filepath.Join(cache, "environments"))
			if e != nil {
				return out, e
			}
			tr.SharedEnvironment = nil
			identityEnvironment = &te.Identity
		}
		tr.Environment = te
		schema, e := ts.LoadSchema(ts.Manifest.Schemas.Configuration, false)
		if e != nil {
			return out, e
		}
		codec, e := tokenizerapp.Open(ctx, tr, c.Tokenizer.Configuration)
		if e != nil {
			return out, e
		}
		configHash, e := hashJSON(c.Tokenizer.Configuration)
		if e != nil {
			codec.Close()
			return out, e
		}
		f := ts.Manifest.Tokenizer
		special := map[string]int64{}
		for k, v := range f.SpecialTokens {
			special[k] = int64(v)
		}
		out.tokenizerIdentity = &TokenizerIdentity{Source: ApplicationSourcePin{Source: ts.Source, Tree: ts.Tree, ManifestSHA256: ts.ManifestSHA256}, Environment: identityEnvironment, Configuration: c.Tokenizer.Configuration, ConfigurationSHA256: configHash, SchemaSHA256: schema.SHA256(), SchemaDocument: string(schema.Document()), Name: f.Name, VocabularySize: int64(f.VocabularySize), SpecialTokens: special, Deterministic: f.Deterministic}
		revision, _ := hashJSON(out.tokenizerIdentity)
		out.codec = codec
		out.tokenizer = codec.Spec(revision)
		out.tokenizerRequest = &tr
		return out, nil
	}
	raw, err := json.Marshal(c.Architecture)
	if err != nil {
		return out, err
	}
	spec, codec, err := training.ResolveArchitectureTokenizer(raw)
	if err != nil {
		return out, fmt.Errorf("external model native tokenizer: %w", err)
	}
	out.tokenizer, out.codec = spec, codec
	return out, nil
}
func externalData(p training.ResolvedParameters) training.ExternalDataParameters {
	return training.ExternalDataParameters{Epochs: p.Epochs, RequestedTokens: p.RequestedTokens, Steps: p.Steps, GlobalBatchSequences: p.BatchSize, SequenceLength: p.SequenceLength, Seed: p.Seed, Order: p.Data, Evaluation: p.Evaluation, CheckpointEvery: p.CheckpointEvery, EvaluateEvery: p.EvaluateEvery, PlannedTokenCapacity: p.PlannedTokenCapacity, ArtifactSelection: p.ArtifactSelection}
}

type externalStage struct {
	prepared    PreparedStage
	parameters  training.ResolvedParameters
	partition   training.RecordPartition
	evaluations []trainerapp.EvaluationRecord
	resolved    trainerapp.Resolved
}

func (s externalSession) prepare(ctx context.Context, prepared PreparedStage) (externalStage, error) {
	var out externalStage
	stage := prepared.Stage
	stage.external = true
	prepared.Stage = stage
	prepared, err := PrepareStage(stage, prepared.BOM, prepared.Inputs)
	if err != nil {
		return out, err
	}
	if err = prepared.BOM.Validate(); err != nil {
		return out, err
	}
	p, err := stage.ResolvePlanningParameters()
	if err != nil {
		return out, err
	}
	if p.Data.Order == "corpus-weighted-shuffle-v1" {
		p.Data.CorpusWeights, err = resolveCorpusWeights(p.Data.CorpusWeights, prepared.BOM.Paths)
		if err != nil {
			return out, err
		}
	}
	transform := training.ConversationTransform{}
	if stage.Conversation != nil {
		transform = *stage.Conversation
	}
	partition, err := training.NewRecordPartitionContextWithTransform(ctx, prepared.Inputs, p, s.codec, stage.Objective, transform, nil)
	if err != nil {
		return out, err
	}
	if stage.Parameters.Steps == 0 && stage.Parameters.Tokens == 0 {
		steps, e := partition.TrainingSteps(ctx)
		if e != nil {
			return out, e
		}
		p, err = stage.ResolveParametersForSteps(steps)
		if err != nil {
			return out, err
		}
	}
	raw, err := partition.TrainingRecords()
	if err != nil {
		return out, err
	}
	tokenized, err := training.NewTokenizedRecordSource(raw, s.codec, stage.Objective, transform)
	if err != nil {
		return out, err
	}
	if !p.Data.RepeatUntilSteps {
		stream, e := training.NewPreparedSequenceSource(tokenized, externalData(p), s.tokenizer, 0)
		if e != nil {
			return out, e
		}
		if e = stream(ctx, func(training.PreparedSequence) error { return nil }); e != nil {
			return out, e
		}
	}
	var original []training.Record
	if err = partition.EvaluationRecords().Stream(ctx, func(r training.Record) error { original = append(original, r); return nil }); err != nil {
		return out, err
	}
	evalSource, err := training.NewTokenizedRecordSource(partition.EvaluationRecords(), s.codec, stage.Objective, transform)
	if err != nil {
		return out, err
	}
	var evaluations []trainerapp.EvaluationRecord
	err = evalSource.Stream(ctx, func(r training.Record) error {
		n := len(evaluations)
		evaluations = append(evaluations, trainerapp.EvaluationRecord{ID: r.ID, Tokens: append(r.Tokens, s.tokenizer.EOSID), LossMask: r.LossMask[1:], TextBytes: int64(len(original[n].Text))})
		return nil
	})
	if err != nil {
		return out, err
	}
	return externalStage{prepared: prepared, parameters: p, partition: partition, evaluations: evaluations}, nil
}
func (b Builder) composeExternal(ctx context.Context, name string, c Compose, prepared []PreparedStage, base *Inspection) (Inspection, error) {
	if err := ValidateName(name); err != nil {
		return Inspection{}, err
	}
	if b.External.World.Nodes > 1 && b.MultiNode.Publish == nil {
		return Inspection{}, fmt.Errorf("external multi-node training requires hostfile/Fuzzball orchestration")
	}
	if len(prepared) != len(c.Stages) {
		return Inspection{}, fmt.Errorf("prepared external stages do not match compose")
	}
	for i := range c.Stages {
		c.Stages[i].external = true
		prepared[i].Stage.external = true
		if c.Stages[i].Parameters.ExternalTrainerParameters == nil {
			c.Stages[i].Parameters.ExternalTrainerParameters = map[string]any{}
		}
		if prepared[i].Stage.Parameters.ExternalTrainerParameters == nil {
			prepared[i].Stage.Parameters.ExternalTrainerParameters = map[string]any{}
		}
	}

	if err := os.MkdirAll(filepath.Join(b.Root, ".waldo-compose"), 0755); err != nil {
		return Inspection{}, err
	}
	lock, err := lockComposeTransaction(filepath.Join(b.Root, ".waldo-compose", name+".lock"))
	if err != nil {
		return Inspection{}, err
	}
	defer unlockComposeTransaction(lock)
	scratch, err := os.MkdirTemp("", "waldo-external-resolve-")
	if err != nil {
		return Inspection{}, err
	}
	defer os.RemoveAll(scratch)
	session, err := b.openExternal(ctx, c, scratch)
	if err != nil {
		return Inspection{}, err
	}
	defer session.close()
	archHash, err := hashJSON(c.Architecture)
	if err != nil {
		return Inspection{}, err
	}
	hashes := session.client.SchemaHashes()
	pin := ApplicationSourcePin{Source: session.source.Source, Tree: session.source.Tree, ManifestSHA256: session.source.ManifestSHA256}
	plan := Plan{Kind: ExternalPlanKind, Schema: 1, Name: name, Architecture: c.Architecture, ArchitectureSHA256: archHash, Interaction: c.Interaction, Trainer: &pin, Tokenizer: session.tokenizerIdentity, Environment: &session.environment.Identity, TrainerSchemas: &TrainerSchemas{ArchitectureDocument: string(session.client.Schemas().Architecture), ParametersDocument: string(session.client.Schemas().Parameters), ArchitectureSHA256: hashes["architecture"], ParametersSHA256: hashes["parameters"]}, Output: session.source.Manifest.Output, Parent: composeParent(c)}
	stages := make([]externalStage, len(prepared))
	for i, p := range prepared {
		if !reflect.DeepEqual(p.Stage, c.Stages[i]) {
			return Inspection{}, fmt.Errorf("prepared external stage %d differs from compose", i+1)
		}
		p.Stage = stageWithInteraction(p.Stage, c.Interaction)
		if len(p.Inputs) == 0 && b.StagePreparer != nil {
			p, err = b.StagePreparer(ctx, p)
			if err != nil {
				return Inspection{}, err
			}
		}
		stages[i], err = session.prepare(ctx, p)
		if err != nil {
			return Inspection{}, err
		}
		resolved, e := session.client.Resolve(ctx, c.Architecture.External.Values, p.Stage.Parameters.ExternalTrainerParameters, externalData(stages[i].parameters), trainerapp.World{World: session.request.World})
		if e != nil {
			return Inspection{}, e
		}
		if stages[i].parameters.Data.Order == "corpus-weighted-shuffle-v1" {
			stages[i].parameters.Data.CorpusWeights, err = resolveCorpusWeights(stages[i].parameters.Data.CorpusWeights, p.BOM.Paths)
			if err != nil {
				return Inspection{}, err
			}
			p.Stage.Parameters.CorpusWeights = stages[i].parameters.Data.CorpusWeights
		}
		stages[i].resolved = resolved
		stages[i].parameters.ExternalTrainerParameters = resolved.Parameters
		p.Stage.Parameters.ExternalTrainerParameters = resolved.Parameters
		stages[i].prepared = p
		corpusHash, e := hashJSON(p.BOM)
		if e != nil {
			return Inspection{}, e
		}
		planned := PlannedStage{Name: p.Stage.Name, Type: p.Stage.Type, Objective: p.Stage.Objective, Parameters: p.Stage.Parameters, CorpusBOMSHA256: corpusHash, PlannedTokens: stages[i].parameters.PlannedTokenCapacity, ExternalTrainerParametersSHA256: resolved.ParametersSHA256}
		if p.Stage.Conversation != nil {
			planned.Conversation = *p.Stage.Conversation
		}
		plan.Stages = append(plan.Stages, planned)
	}
	if err = validateExternalPlan(plan); err != nil {
		return Inspection{}, err
	}
	id, err := hashJSON(plan)
	if err != nil {
		return Inspection{}, err
	}
	destination := filepath.Join(b.Root, name)
	existing, err := Inspect(b.Root, name)
	if err == nil {
		if existing.Model.ID != id {
			return Inspection{}, fmt.Errorf("external model plan differs; use a new model name or an external base")
		}
	} else if !os.IsNotExist(err) {
		return Inspection{}, err
	} else {
		now := formatTime(b.clock()())
		record := ModelRecord{Kind: ExternalModelKind, Schema: 1, ID: id, Name: name, PlanSHA256: id, ArchitectureSHA256: archHash, Architecture: c.Architecture, Interaction: c.Interaction, Created: now, Updated: now, Parent: plan.Parent}
		if err = initializeModel(b.Root, destination, plan, record); err != nil {
			return Inspection{}, err
		}
		if base != nil {
			initial, e := resolveRunInitialization(*base, c.Base.RunID)
			if e != nil {
				return Inspection{}, e
			}
			if initial == nil {
				return Inspection{}, fmt.Errorf("external base has no weights")
			}
			if e = copyArtifactFile(initial.Path, filepath.Join(destination, plan.Parent.Artifact.Path)); e != nil {
				return Inspection{}, e
			}
		}
	}
	if err = writeJSONAtomic(filepath.Join(destination, "COMPOSE.json"), c); err != nil {
		return Inspection{}, err
	}
	if _, err = ArchiveCompose(destination, c, b.ComposeName); err != nil {
		return Inspection{}, err
	}
	current, err := Inspect(b.Root, name)
	if err != nil {
		return Inspection{}, err
	}
	if err = fillLineage(b.Root, current, base, func(m string) { b.report(Progress{Phase: "lineage", Message: m}) }); err != nil {
		return Inspection{}, err
	}
	for i, stage := range stages {
		current, err = Inspect(b.Root, name)
		if err != nil {
			return Inspection{}, err
		}
		if i < len(current.Runs) && current.Runs[i].State == RunComplete {
			continue
		}
		if err = b.runExternal(ctx, current, c, stage, session); err != nil {
			return Inspection{}, err
		}

	}
	if b.StageReleaser != nil {
		for _, stage := range stages {
			if err = b.StageReleaser(stage.prepared); err != nil {
				return Inspection{}, err
			}
		}
	}
	return Inspect(b.Root, name)
}
func externalExecution(s externalSession, r trainerapp.Resolved) (training.Execution, error) {
	launches := []training.ExternalLaunch{}
	requests := []applaunch.Request{}
	for _, command := range []string{"resolve", "train"} {
		r := s.request
		r.Command = command
		requests = append(requests, r)
	}
	if s.tokenizerRequest != nil {
		r := *s.tokenizerRequest
		r.Command = "serve"
		requests = append(requests, r)
	}
	for _, request := range requests {
		e, err := applaunch.Prepare(request)
		if err != nil {
			return training.Execution{}, err
		}
		{
			launch := training.ExternalLaunch{Profile: e.Profile, Launcher: e.Launcher, Directory: "$SOURCE", Environment: map[string]string{"HOME": "$HOME", "PATH": "$ENV/bin"}}
			for _, arg := range e.Argv {
				launch.Argv = append(launch.Argv, strings.ReplaceAll(arg, request.Environment.Run.CachePath, "$ENV"))
			}
			for _, entry := range e.Environment {
				key, value, ok := strings.Cut(entry, "=")
				if ok && key != "HOME" && key != "PATH" {
					launch.Environment[key] = value
				}
			}
			launches = append(launches, launch)
		}
	}

	evidence := s.environment.Run.ExternalEnvironmentEvidence
	evidence.Driver = r.Runtime.Driver
	evidence.CUDA = r.Runtime.CUDA
	var tokenizerRuntime map[string]string
	if codec, ok := s.codec.(*tokenizerapp.Codec); ok {
		tokenizerRuntime = codec.Runtime
	}
	environments := map[string]training.ExternalEnvironmentEvidence{"trainer": evidence}
	if s.tokenizerRequest != nil {
		environments["tokenizer"] = s.tokenizerRequest.Environment.Run.ExternalEnvironmentEvidence
	}
	return training.Execution{Backend: training.Identity{Name: "external", Revision: s.source.ManifestSHA256}, Framework: "external", Runtime: "Python " + s.environment.Identity.InterpreterVersion, Host: training.Host{OS: runtime.GOOS, Architecture: runtime.GOARCH}, Nodes: s.request.World.Nodes, WorldSize: s.request.World.WorldSize, External: &training.ExternalExecution{Frameworks: r.Runtime.Frameworks, Devices: r.Runtime.Devices, Launches: launches, Profile: s.request.Profile, Launcher: externalLauncher(s.request.Profile), Determinism: "required", Batch: training.ExternalBatch{MicroBatchSequences: r.Batch.MicroBatchSequences, AccumulationSteps: r.Batch.AccumulationSteps}, Environments: environments, TokenizerRuntime: tokenizerRuntime}}, nil
}
func (b Builder) runExternal(ctx context.Context, inspection Inspection, c Compose, p externalStage, s externalSession) error {
	stage := p.prepared.Stage
	execution, err := externalExecution(s, p.resolved)
	if err != nil {
		return err
	}
	execution.External.Hosts = append([]string(nil), b.External.Hosts...)
	execution.External.Launches = append(execution.External.Launches, b.MultiNode.ExternalLaunches...)
	if err = execution.External.Validate(execution.WorldSize, p.parameters.BatchSize); err != nil {
		return err
	}
	corpusHash, err := hashJSON(p.prepared.BOM)
	if err != nil {
		return err
	}
	initial, err := resolveInitialization(inspection)
	if err != nil {
		return err
	}
	var run RunRecord
	var pin RunPin
	var bom RunBOM
	for i, old := range inspection.Runs {
		if inspection.RunBOMs[i].Stage == stage.Name {
			run = old
			pin = inspection.Model.Runs[i]
			bom = inspection.RunBOMs[i]
			break
		}
	}
	if run.ID != "" {
		if run.State != RunInterrupted && run.State != RunRunning {
			return fmt.Errorf("external run %s is %s and cannot resume", run.ID, run.State)
		}
		if !sameExecution(bom.Execution, execution) || !sameExternalJSON(bom.Parameters, p.parameters) || bom.CorpusBOMSHA256 != corpusHash || !reflect.DeepEqual(EvaluationSetValue(bom.EvaluationSet), p.partition.Evaluation) {
			return fmt.Errorf("external resume parameters, execution or data changed")
		}
	} else {
		id, e := b.identifier()()
		if e != nil {
			return e
		}
		bom = RunBOM{Kind: ExternalBOMKind, Schema: 1, Subject: "training-run", ID: id, ModelID: inspection.Model.ID, Stage: stage.Name, StageType: stage.Type, Ordinal: len(inspection.Runs) + 1, Objective: stage.Objective, Execution: execution, ArchitectureSHA256: inspection.Model.ArchitectureSHA256, CorpusBOMSHA256: corpusHash, CorpusBOM: p.prepared.BOM, Parameters: p.parameters, ExternalTrainerParametersSHA256: p.resolved.ParametersSHA256, EvaluationSet: &p.partition.Evaluation, Initialization: initial}
		if stage.Conversation != nil {
			bom.Conversation = *stage.Conversation
		}
		if p.parameters.DistributionPolicy == corpus.DistributionPolicyDistributable {
			review, e := corpus.ReviewDistributable(p.prepared.BOM)
			if e != nil {
				return e
			}
			bom.DistributionReview = &review
		}
		hash, e := hashJSON(bom)
		if e != nil {
			return e
		}
		pin = RunPin{ID: id, Stage: stage.Name, Ordinal: bom.Ordinal, State: RunPlanned, Backend: execution.Backend, BOMSHA256: hash}
		run = RunRecord{Kind: ExternalRunKind, Schema: 1, ID: id, State: RunPlanned, BOMSHA256: hash, Planned: formatTime(b.clock()()), External: &ExternalProgress{}}
		inspection.Model.Runs = append(inspection.Model.Runs, pin)
	}
	directory := filepath.Join(inspection.Path, "runs", runDirectoryName(pin))
	if run.State == RunPlanned {
		if err = writeJSONAtomic(filepath.Join(directory, "RUN-BOM.json"), bom); err != nil {
			return err
		}
	}
	home := filepath.Join(directory, "scratch")
	if err = os.MkdirAll(home, 0700); err != nil {
		return err
	}
	request := s.request
	request.Scratch = home
	client, err := trainerapp.Open(ctx, request, []string{stage.Objective})
	if err != nil {
		return err
	}
	begin := trainerapp.Begin{Paths: trainerapp.Paths{Artifacts: filepath.Join(directory, "artifacts"), Checkpoints: filepath.Join(home, "checkpoints"), Scratch: home}, ModelID: inspection.Model.ID, RunID: run.ID, Stage: stage.Name, Objective: stage.Objective, Data: externalData(p.parameters), Architecture: c.Architecture.External.Values, ArchitectureSHA256: inspection.Model.ArchitectureSHA256, Parameters: p.resolved.Parameters, ParametersSHA256: p.resolved.ParametersSHA256, Batch: p.resolved.Batch, Tokenizer: s.tokenizer, EvaluationSet: p.partition.Evaluation, Determinism: "required", World: request.World, CheckpointDirectory: filepath.Join(directory, "bundles"), ExecutionConfig: trainerapp.ExecutionConfig{Profile: request.Profile, Launcher: externalLauncher(request.Profile), TrainerEnvironment: s.environment.Run.ExternalEnvironmentEvidence}}
	for _, d := range []string{begin.Paths.Artifacts, begin.Paths.Checkpoints, begin.CheckpointDirectory} {
		if err = os.MkdirAll(d, 0700); err != nil {
			return err
		}
	}
	trainerHash, _ := hashJSON(inspection.Plan.Trainer)
	if s.tokenizerRequest != nil {
		begin.ExecutionConfig.TokenizerEnvironment = s.tokenizerRequest.Environment.Run.ExternalEnvironmentEvidence
	}
	tokenHash, _ := hashJSON(s.tokenizer)
	environmentHash, _ := hashJSON(s.environment.Identity)
	begin.CheckpointIdentity = trainerapp.CheckpointIdentity{RunBOMSHA256: run.BOMSHA256, TrainerSHA256: trainerHash, TokenizerSHA256: tokenHash, EnvironmentSHA256: environmentHash}
	if !sameExternalJSON(bom.Initialization, initial) {
		return fmt.Errorf("external initialization no longer matches the run BOM")
	}
	if initial != nil {
		v := initial
		begin.Initialization = &training.WorkerInitialization{SourceType: v.SourceType, SourceID: v.SourceID, SourceRunID: v.SourceRunID, Artifact: v.Artifact, Path: v.Path}
	}
	if run.External == nil {
		run.External = &ExternalProgress{}
	}
	begin.PriorCheckpoints = run.External.Checkpoints
	begin.PriorEvaluations = run.External.Evaluations
	step := int64(0)
	if len(run.External.Checkpoints) > 0 {
		begin.Resume, err = trainerapp.LoadCheckpoint(begin, run.External.Checkpoints[len(run.External.Checkpoints)-1])
		if err != nil {
			return err
		}
		step = begin.Resume.Step
	}
	raw, err := p.partition.TrainingRecords()
	if err != nil {
		return err
	}
	tokenized, err := training.NewTokenizedRecordSource(raw, s.codec, stage.Objective, bom.Conversation)
	if err != nil {
		return err
	}
	source, err := training.CachedPreparedSequenceSource(tokenized, begin.Data, s.tokenizer, step, b.PreparedCacheDirectory, run.BOMSHA256, run.BOMSHA256, b.PreparedCacheMaxBytes)
	if err != nil {
		return err
	}
	now := formatTime(b.clock()())
	run.State = RunRunning
	run.Error = ""
	run.Finished = ""
	if run.Started == "" {
		run.Started = now
	}
	run.Attempts = append(run.Attempts, RunAttempt{Ordinal: len(run.Attempts) + 1, Started: now, State: RunRunning, ResumeStep: step})
	persist := func() error {
		return persistRunAndPin(inspection.Path, directory, &inspection.Model, pin, run, b.clock()())
	}
	if err = persist(); err != nil {
		return err
	}
	complete, trainErr := func() (trainerapp.Complete, error) {
		if request.World.Nodes > 1 {
			if b.MultiNode.Publish == nil {
				return trainerapp.Complete{}, fmt.Errorf("external multi-node training requires hostfile/Fuzzball orchestration")
			}
			node := ExternalNodePlan{Compose: c, Plan: inspection.Plan, BOM: bom, Begin: begin, ExecutionConfig: begin.ExecutionConfig, CheckpointIdentity: begin.CheckpointIdentity, CheckpointDirectory: begin.CheckpointDirectory, Python: b.External.Python}
			node.Begin.Resume = nil
			if len(run.External.Checkpoints) > 0 {
				ref := run.External.Checkpoints[len(run.External.Checkpoints)-1]
				node.Checkpoint = &ref
			}
			ordinal := 0
			for i, st := range c.Stages {
				if st.Name == stage.Name {
					ordinal = i + 1
				}
			}
			if err := b.MultiNode.Publish(MultiNodePlan{Kind: ExternalMultiNodePlanKind, Schema: MultiNodePlanSchema, RunID: run.ID, Stage: stage.Name, StageOrdinal: ordinal, StageCount: len(c.Stages), Nodes: request.World.Nodes, External: &node}); err != nil {
				return trainerapp.Complete{}, err
			}
		}
		return client.Train(ctx, begin, p.evaluations, source, func(e trainerapp.Event) error {
			if e.DurableCheckpoint != nil {
				run.External.Checkpoints = append(run.External.Checkpoints, *e.DurableCheckpoint)
			}
			if e.Evaluation != nil {
				run.External.Evaluations = append(run.External.Evaluations, *e.Evaluation)
			}
			telemetry := e.Telemetry()
			b.report(Progress{Phase: "training", Stage: stage.Name, RunID: run.ID, Training: &telemetry})
			return errors.Join(persist(), ctx.Err())
		})
	}()
	run.Finished = formatTime(b.clock()())
	run.State = RunComplete
	if trainErr != nil {
		run.Error = trainErr.Error()
		run.State = RunFailed
		if len(run.External.Checkpoints) > 0 && !training.IsNonRetryableWorkerError(trainErr) {
			run.State = RunInterrupted
		}
	} else {
		observation := training.Observation{Steps: complete.Steps, ConsumedTokens: complete.ConsumedTokens, Consumption: complete.Consumption, SelectedCheckpoint: complete.SelectedCheckpoint}
		for _, a := range complete.Artifacts {
			artifact := a.Artifact
			artifact.Path = filepath.ToSlash(filepath.Join("artifacts", artifact.Path))
			observation.Artifacts = append(observation.Artifacts, artifact)
		}
		for _, e := range complete.Evaluations {
			observation.Evaluations = append(observation.Evaluations, *(trainerapp.Event{Evaluation: &e}.Telemetry().Evaluation))
		}
		run.Observation = &observation
	}
	attempt := &run.Attempts[len(run.Attempts)-1]
	attempt.Finished = run.Finished
	attempt.State = run.State
	attempt.Error = run.Error
	return errors.Join(trainErr, persist())
}

// CheckExternalCompose validates every stage against static pinned schemas.
func (b Builder) CheckExternalCompose(ctx context.Context, c Compose) error {
	_, err := b.externalSource(ctx, c)
	if err == nil && c.Tokenizer != nil {
		_, err = b.externalTokenizerSource(ctx, c)
	}
	return err
}
func (b Builder) evaluateExternal(ctx context.Context, inspection Inspection, prepared PreparedStage) (Evaluation, error) {
	// Evaluate-only is a standalone scoring command, not a training rendezvous.
	b.External.Profile = "single-process"
	b.External.World = applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
	var c Compose
	if err := readJSON(filepath.Join(inspection.Path, "COMPOSE.json"), &c); err != nil {
		return Evaluation{}, err
	}
	c.Stages = []Stage{prepared.Stage}
	c.Stages[0].external = true
	scratch, err := os.MkdirTemp("", "waldo-external-evaluate-")
	if err != nil {
		return Evaluation{}, err
	}
	defer os.RemoveAll(scratch)
	session, err := b.openExternal(ctx, c, scratch)
	if err != nil {
		return Evaluation{}, err
	}
	defer session.close()
	if !reflect.DeepEqual(session.tokenizerIdentity, inspection.Plan.Tokenizer) {
		return Evaluation{}, fmt.Errorf("evaluation tokenizer identity changed")
	}
	if session.source.Source != inspection.Plan.Trainer.Source || session.source.Tree != inspection.Plan.Trainer.Tree || session.source.ManifestSHA256 != inspection.Plan.Trainer.ManifestSHA256 || session.environment.Identity != *inspection.Plan.Environment {
		return Evaluation{}, fmt.Errorf("evaluation application identity changed")
	}
	p, err := session.prepare(ctx, prepared)
	if err != nil {
		return Evaluation{}, err
	}
	r, err := session.client.Resolve(ctx, c.Architecture.External.Values, p.parameters.ExternalTrainerParameters, externalData(p.parameters), trainerapp.World{World: session.request.World})
	if err != nil {
		return Evaluation{}, err
	}
	initial, err := resolveInitialization(inspection)
	if err != nil {
		return Evaluation{}, err
	}
	if initial == nil {
		return Evaluation{}, fmt.Errorf("external model has no weights to evaluate")
	}
	corpusHash, err := hashJSON(prepared.BOM)
	if err != nil {
		return Evaluation{}, err
	}
	trainerHash, _ := hashJSON(inspection.Plan.Trainer)
	tokenHash, _ := hashJSON(session.tokenizer)
	envHash, _ := hashJSON(session.environment.Identity)
	begin := trainerapp.Begin{ModelID: inspection.Model.ID, RunID: "evaluate", Stage: prepared.Stage.Name, Objective: prepared.Stage.Objective, Data: externalData(p.parameters), Architecture: c.Architecture.External.Values, ArchitectureSHA256: inspection.Model.ArchitectureSHA256, Parameters: r.Parameters, ParametersSHA256: r.ParametersSHA256, Batch: r.Batch, Tokenizer: session.tokenizer, EvaluationSet: p.partition.Evaluation, Determinism: "required", World: session.request.World, Paths: trainerapp.Paths{Scratch: scratch, Artifacts: filepath.Join(scratch, "artifacts"), Checkpoints: filepath.Join(scratch, "checkpoints")}, CheckpointDirectory: filepath.Join(scratch, "bundles"), CheckpointIdentity: trainerapp.CheckpointIdentity{RunBOMSHA256: corpusHash, TrainerSHA256: trainerHash, TokenizerSHA256: tokenHash, EnvironmentSHA256: envHash}, Initialization: &training.WorkerInitialization{SourceType: initial.SourceType, SourceID: initial.SourceID, SourceRunID: initial.SourceRunID, Artifact: initial.Artifact, Path: initial.Path}}
	measured, err := session.client.Evaluate(ctx, begin, p.evaluations)
	if err != nil {
		return Evaluation{}, err
	}
	return Evaluation{Loss: measured.Loss, Set: p.partition.Evaluation, WeightsSHA256: initial.Artifact.SHA256, CorpusBOMSHA256: corpusHash}, nil
}

func sameExternalJSON(a, b any) bool {
	x, e := hashJSON(a)
	y, f := hashJSON(b)
	return e == nil && f == nil && x == y
}

func (s externalSession) close() {
	if c, ok := s.codec.(interface{ Close() error }); ok {
		c.Close()
	}
}

func (b Builder) externalTokenizerSource(ctx context.Context, c Compose) (application.ResolvedSource, error) {
	cache := b.External.Cache
	if cache == "" {
		cache = filepath.Join(b.Root, ".applications")
	}
	resolve := b.External.ResolveSource
	if resolve == nil {
		resolve = application.ResolveSource
	}
	source, err := resolve(ctx, filepath.Join(cache, "sources"), c.Tokenizer.Source, "waldo-tokenizer", c.Tokenizer.Environment)
	if err != nil {
		return source, err
	}
	if source.Manifest.Tokenizer == nil {
		return source, fmt.Errorf("tokenizer manifest requires static tokenizer facts")
	}
	if err = source.Manifest.Tokenizer.Validate(); err != nil {
		return source, err
	}
	schema, err := source.LoadSchema(source.Manifest.Schemas.Configuration, false)
	if err != nil {
		return source, err
	}
	return source, schema.Validate(c.Tokenizer.Configuration)
}
