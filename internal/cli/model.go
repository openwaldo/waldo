// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bufio"
	"bytes"
	stdcontext "context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"text/tabwriter"
	"time"
	"unicode/utf8"

	"github.com/openwaldo/waldo/internal/calibration"
	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/disclosure"
	"github.com/openwaldo/waldo/internal/host"
	waldoindex "github.com/openwaldo/waldo/internal/index"
	"github.com/openwaldo/waldo/internal/inference"
	"github.com/openwaldo/waldo/internal/lookaside"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/modelexport"
	"github.com/openwaldo/waldo/internal/modelquant"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/openwaldo/waldo/internal/signing"
	"github.com/openwaldo/waldo/internal/training"
	"golang.org/x/term"
	"gopkg.in/yaml.v3"
)

func runModelForecast(context Context, args []string, stdout, stderr io.Writer) error {
	if boolOption(context, "preflight") {
		return fmt.Errorf("--preflight was renamed because it is not a required training preflight; use --measure-tokenizer only when you intentionally want an optional, expensive, exact full-corpus tokenizer analysis")
	}
	if len(args) == 1 {
		isCompose, err := model.IsComposeFile(args[0])
		if err != nil {
			return err
		}
		if !isCompose {
			isCompose, err = composeLookingForecastInput(args[0])
			if err != nil {
				return err
			}
		}
		if isCompose {
			return runModelComposeForecast(context, args[0], stdout, stderr)
		}
	}
	if measureTokenizerOption(context) {
		return fmt.Errorf("--measure-tokenizer requires exactly one model compose")
	}
	return runModelIndexForecast(context, args, stdout, stderr)
}

func composeLookingForecastInput(path string) (bool, error) {
	extension := strings.ToLower(filepath.Ext(path))
	if extension != ".yaml" && extension != ".yml" && extension != ".json" {
		return false, nil
	}
	info, err := os.Stat(path)
	if os.IsNotExist(err) {
		// A single metadata filename is the documented compose form. Existing
		// index and manifest files are identified by their kind and resolved
		// through the normal index path; any other file is reported as an
		// invalid compose.
		return true, nil
	}
	if err != nil {
		return false, err
	}
	if info.IsDir() {
		return false, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return false, err
	}
	var header struct {
		Kind string `json:"kind" yaml:"kind"`
	}
	decode := yaml.Unmarshal
	if extension == ".json" {
		decode = json.Unmarshal
	}
	if err := decode(data, &header); err != nil {
		return true, nil
	}
	return header.Kind != "index" && header.Kind != "manifest", nil
}

func runModelComposeForecast(context Context, path string, stdout, progress io.Writer) error {
	compose, composePath, err := model.LoadCompose(path)
	if err != nil {
		return err
	}
	var preflight *composePreflightReport
	if measureTokenizerOption(context) {
		cache, err := lookaside.DefaultCache()
		if err != nil {
			return err
		}
		compose, err = resolveComposeTokenizerTraining(context, compose, cache, progress)
		if err != nil {
			return err
		}
		measured, err := preflightCompose(context, compose, cache, progress)
		if err != nil {
			return err
		}
		preflight = &measured
	}
	builder, err := configuredModelBuilder(context, progress)
	if err != nil {
		return err
	}
	compose, err = builder.ResolveCompose(context.Execution, "", compose, false)
	if err != nil {
		return err
	}
	calibrations, err := configuredForecastCalibration()
	if err != nil {
		return err
	}
	report, err := model.ForecastComposeWithCalibration(compose, calibrations)
	if err != nil {
		return err
	}
	forecastBuilder, err := configuredForecastBuilder(context)
	if err != nil {
		return err
	}
	hostForecast, err := forecastComposeHost(context, forecastBuilder, compose, report)
	if err != nil {
		return err
	}
	compareHosts := boolOption(context, "compare-hosts")
	if context.JSON {
		visible := visibleModelForecast(report, compareHosts)
		return writeJSON(stdout, struct {
			Compose              string                  `json:"compose"`
			Forecast             model.ResourceForecast  `json:"forecast"`
			Host                 model.HostForecast      `json:"host"`
			TokenizerMeasurement *composePreflightReport `json:"tokenizer_measurement,omitempty"`
		}{Compose: composePath, Forecast: visible, Host: hostForecast, TokenizerMeasurement: preflight})
	}
	fmt.Fprintf(stdout, "COMPOSE:     %s\n", composePath)
	writeModelForecast(stdout, report, hostForecast, compareHosts, &compose.Architecture)
	if preflight != nil {
		writeComposePreflight(stdout, *preflight)
	}
	return nil
}

func measureTokenizerOption(context Context) bool {
	return boolOption(context, "measure-tokenizer")
}

func runModelIndexForecast(context Context, paths []string, stdout, warnings io.Writer) error {
	targets, err := resolveIndexArgumentsWithWarning(context.Execution, paths, warnings)
	if err != nil {
		return err
	}
	policy, err := corpus.NewLicensePolicy(nil, nil)
	if err != nil {
		return err
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		return err
	}
	bom, err := corpus.BuildBOM(context.Execution, targets, policy, cache)
	if err != nil {
		return err
	}
	calibrations, err := configuredForecastCalibration()
	if err != nil {
		return err
	}
	preset, report, err := model.ForecastIndexSelectionWithCalibration(bom.Totals.Tokens, calibrations)
	if err != nil {
		return err
	}
	parameters, err := preset.Architecture.Forecast()
	if err != nil {
		return err
	}
	if _, err := cache.PurgeUsed(); err != nil {
		return fmt.Errorf("purge successful forecast cache: %w", err)
	}
	builder, err := configuredForecastBuilder(context)
	if err != nil {
		return err
	}
	hostForecast, err := forecastIndexHost(context, builder, bom.Totals.Tokens, report)
	if err != nil {
		return err
	}
	compareHosts := boolOption(context, "compare-hosts")
	if context.JSON {
		visible := visibleModelForecast(report, compareHosts)
		return writeJSON(stdout, struct {
			Index      any                    `json:"index"`
			Paths      []string               `json:"paths"`
			Preset     string                 `json:"preset"`
			Parameters uint64                 `json:"approximate_parameters"`
			Tokens     int64                  `json:"tokens"`
			Budget     string                 `json:"budget"`
			Forecast   model.ResourceForecast `json:"forecast"`
			Host       model.HostForecast     `json:"host"`
		}{Index: bom.Index, Paths: bom.Paths, Preset: preset.Name, Parameters: parameters.ApproximateParameters, Tokens: bom.Totals.Tokens, Budget: "one-pass", Forecast: visible, Host: hostForecast})
	}
	fmt.Fprintf(stdout, "MODEL:       %s\n", preset.Name)
	fmt.Fprintln(stdout, "BUDGET:      one pass")
	writeModelForecast(stdout, report, hostForecast, compareHosts, &preset.Architecture)
	return nil
}

func writeModelForecast(stdout io.Writer, report model.ResourceForecast, hostForecast model.HostForecast, compareHosts bool, architecture *model.Architecture) {
	fmt.Fprintf(stdout, "PARAMETERS:  %s\n", humanModelParameters(report.ApproximateParameters))
	fitness := report.Fitness
	if architecture != nil && fitness.Architecture.TotalParameters == 0 {
		if architecture.Validate() == nil {
			fallback, err := model.AnalyzeArchitecture(*architecture)
			if err == nil {
				fitness.Architecture = fallback
			}
		} else {
			tokenParameters := architecture.VocabularySize * architecture.HiddenSize
			if !architecture.TieEmbeddings {
				tokenParameters *= 2
			}
			fitness.Architecture.TokenIOParameters = tokenParameters
			fitness.Architecture.TokenIOPercent = 100 * float64(tokenParameters) / float64(report.ApproximateParameters)
		}
	}
	if architecture != nil && report.ApproximateParameters > 0 {
		tokenParameters := fitness.Architecture.TokenIOParameters
		share := fitness.Architecture.TokenIOPercent
		fmt.Fprintf(stdout, "TOKEN I/O:   %s (%.1f%% of parameters)\n", humanModelParameters(tokenParameters), share)
		if fitness.Architecture.TotalParameters > 0 {
			fmt.Fprintf(stdout, "CORE:        %s (%.1f%% of parameters)\n", humanModelParameters(fitness.Architecture.NonEmbeddingParameters), 100-share)
			fmt.Fprintf(stdout, "ALLOCATION:  attention %.1f%% / MLP %.1f%% / embedding %.1f%% / other %.1f%%\n",
				fitness.Architecture.AttentionPercent, fitness.Architecture.MLPPercent,
				fitness.Architecture.EmbeddingPercent, fitness.Architecture.OtherPercent)
			fmt.Fprintf(stdout, "PROJECTIONS: Q %s / K %s / V %s / O %s per layer; %d Q heads / %d KV heads\n",
				humanModelParameters(fitness.Architecture.QueryParametersPerLayer), humanModelParameters(fitness.Architecture.KeyParametersPerLayer),
				humanModelParameters(fitness.Architecture.ValueParametersPerLayer), humanModelParameters(fitness.Architecture.AttentionOutputParametersPerLayer),
				fitness.Architecture.GQAQueryHeads, fitness.Architecture.GQAKeyValueHeads)
			fmt.Fprintf(stdout, "MLP:         %s per layer (SwiGLU gate + up + down)\n",
				humanModelParameters(fitness.Architecture.MLPGateParametersPerLayer+fitness.Architecture.MLPUpParametersPerLayer+fitness.Architecture.MLPDownParametersPerLayer))
			fmt.Fprintf(stdout, "NORMS/BIAS:  %s / %s; positional embeddings %s (RoPE)\n",
				humanModelParameters(fitness.Architecture.NormalizationParameters), humanModelParameters(fitness.Architecture.BiasParameters),
				humanModelParameters(fitness.Architecture.PositionalEmbeddingParameters))
		}
		if share > 50 {
			fmt.Fprintln(stdout, "WARNING:     token input/output weights exceed 50% of model capacity")
		}
	}
	if len(report.EpochDerivedStages) == 0 {
		fmt.Fprintf(stdout, "TOKENS:      %s\n", humanCount(report.PlannedTokens))
	} else if report.PlannedTokens > 0 {
		fmt.Fprintf(stdout, "TOKENS:      at least %s plus %d epoch-derived stage(s)\n", humanCount(report.PlannedTokens), len(report.EpochDerivedStages))
	} else {
		fmt.Fprintf(stdout, "TOKENS:      derived from %d epoch-driven stage(s) at training preflight\n", len(report.EpochDerivedStages))
	}
	if len(report.EpochDerivedStages) > 0 {
		fmt.Fprintf(stdout, "EPOCHS:      %s resolve during training preflight\n", strings.Join(report.EpochDerivedStages, ", "))
	}
	contextFitness := fitness.Context
	if contextFitness.ContextTokens == 0 && architecture != nil {
		contextFitness.ContextTokens = architecture.ContextTokens
		contextFitness.ExpectedUntrainedTokenLoss = math.Log(float64(architecture.VocabularySize))
	}
	if contextFitness.EffectiveContextBytes != nil {
		fmt.Fprintf(stdout, "CONTEXT:     %d tokens = %.0f UTF-8 bytes (characters <= bytes)\n", contextFitness.ContextTokens, *contextFitness.EffectiveContextBytes)
	} else {
		fmt.Fprintf(stdout, "CONTEXT:     %d tokens; corpus bytes/token measurement required\n", contextFitness.ContextTokens)
	}
	fmt.Fprintf(stdout, "INITIAL LOSS: %.4f expected for uniform logits (ln vocabulary size)\n", contextFitness.ExpectedUntrainedTokenLoss)
	for _, stage := range fitness.Stages {
		fmt.Fprintf(stdout, "STAGE %s: %s tokens/step, %s steps, %.2f tokens/core parameter, warmup %.1f%%, warmdown %.1f%%\n",
			stage.Name, humanCount(stage.GlobalTokensPerOptimizerStep), humanInteger(stage.OptimizerSteps), stage.TokensPerNonEmbeddingParameter, stage.WarmupPercent, stage.WarmdownPercent)
	}
	if fitness.Schema != 0 {
		fmt.Fprintf(stdout, "COMPUTE:     %.3e FLOPs conventional 6ND; %.3e architecture-aware\n",
			fitness.Compute.ConventionalTrainingFLOPs, fitness.Compute.ArchitectureAwareTrainingFLOPs)
	}
	for _, warning := range fitness.Warnings {
		fmt.Fprintf(stdout, "WARNING:     [%s] %s\n", warning.Code, warning.Message)
	}
	if fitness.Prediction.Status != "" {
		fmt.Fprintf(stdout, "PREDICTION:  %s — %s\n", fitness.Prediction.Status, fitness.Prediction.Reason)
	}
	fmt.Fprintln(stdout)
	writeHostModelForecast(stdout, hostForecast)
	if !compareHosts {
		return
	}
	fmt.Fprintln(stdout)
	fmt.Fprintln(stdout, "HOST COMPARISON")
	fmt.Fprintln(stdout)
	writeHostComparison(stdout, report)
}

func writeHostComparison(stdout io.Writer, report model.ResourceForecast) {
	if len(report.Configurations) == 0 {
		fmt.Fprintf(stdout, "NOTE:        %s\n", singleLine(report.CatalogNote))
		return
	}
	type row struct {
		manufacturer string
		accelerator  string
		GPUs         string
		nodes        string
		memory       string
		duration     string
	}
	rows := make([]row, 0, len(report.Configurations))
	observedRuns := 0
	manufacturerWidth, acceleratorWidth := len("MFR"), len("ACCELERATOR")
	GPUsWidth, nodesWidth := len("GPUS"), len("NODES")
	memoryWidth, durationWidth := len("MEMORY/GPU"), len("APPROX. TIME")
	for _, configuration := range report.Configurations {
		if configuration.EstimateSource == "observed-runs" {
			observedRuns += configuration.ObservedRuns
		}
		candidate := row{
			manufacturer: configuration.Manufacturer,
			accelerator:  configuration.Accelerator,
			GPUs:         fmt.Sprintf("%d", configuration.GPUs),
			nodes:        fmt.Sprintf("%d", configuration.Nodes),
			memory:       hardwareMemory(configuration.MemoryPerGPUBytes),
			duration:     approximateDuration(configuration.ApproximateSeconds),
		}
		rows = append(rows, candidate)
		manufacturerWidth = max(manufacturerWidth, len(candidate.manufacturer))
		acceleratorWidth = max(acceleratorWidth, len(candidate.accelerator))
		GPUsWidth = max(GPUsWidth, len(candidate.GPUs))
		nodesWidth = max(nodesWidth, len(candidate.nodes))
		memoryWidth = max(memoryWidth, len(candidate.memory))
		durationWidth = max(durationWidth, len(candidate.duration))
	}
	if observedRuns > 0 {
		label := "runs"
		if observedRuns == 1 {
			label = "run"
		}
		fmt.Fprintf(stdout, "CALIBRATION: %d completed local %s applied\n\n", observedRuns, label)
	}
	fmt.Fprintf(stdout, "%*s  %*s  %-*s  %-*s  %*s  %*s\n", GPUsWidth, "GPUS", nodesWidth, "NODES", manufacturerWidth, "MFR", acceleratorWidth, "ACCELERATOR", memoryWidth, "MEMORY/GPU", durationWidth, "APPROX. TIME")
	for _, candidate := range rows {
		fmt.Fprintf(stdout, "%*s  %*s  %-*s  %-*s  %*s  %*s\n", GPUsWidth, candidate.GPUs, nodesWidth, candidate.nodes, manufacturerWidth, candidate.manufacturer, acceleratorWidth, candidate.accelerator, memoryWidth, candidate.memory, durationWidth, candidate.duration)
	}
}

func writeHostModelForecast(stdout io.Writer, forecast model.HostForecast) {
	execution := forecast.Execution
	fmt.Fprintf(stdout, "HOST:        %s/%s\n", execution.Host.OS, execution.Host.Architecture)
	if execution.Backend.Name == "" {
		fmt.Fprintln(stdout, "BACKEND:     unavailable")
	} else {
		fmt.Fprintf(stdout, "BACKEND:     %s@%s\n", execution.Backend.Name, execution.Backend.Revision)
		fmt.Fprintf(stdout, "RUNTIME:     %s\n", singleLine(execution.Runtime))
	}
	if len(execution.Accelerators) == 0 {
		fmt.Fprintln(stdout, "ACCELERATOR: CPU")
	} else if len(execution.Accelerators) == 1 {
		accelerator := execution.Accelerators[0]
		fmt.Fprintf(stdout, "ACCELERATOR: %s\n", acceleratorDisplay(accelerator))
	} else {
		accelerator := execution.Accelerators[0]
		fmt.Fprintf(stdout, "ACCELERATOR: %d x %s\n", len(execution.Accelerators), acceleratorDisplay(accelerator))
	}
	if forecast.RequiredMemory > 0 && forecast.AvailableMemory > 0 {
		fmt.Fprintf(stdout, "MEMORY:      %s required / %s available\n", humanBytesUint(forecast.RequiredMemory), humanBytesUint(forecast.AvailableMemory))
	}
	fmt.Fprintf(stdout, "READY:       %s\n", readiness(forecast.Ready))
	if !forecast.Ready {
		fmt.Fprintf(stdout, "REASON:      %s\n", singleLine(forecast.Reason))
		if forecast.Recommendation != "" {
			fmt.Fprintf(stdout, "RECOMMEND:   %s\n", singleLine(forecast.Recommendation))
		}
		return
	}
	if forecast.ApproximateSeconds != nil {
		fmt.Fprintf(stdout, "TIME:        %s\n", approximateDuration(*forecast.ApproximateSeconds))
		fmt.Fprintf(stdout, "ESTIMATE:    %s\n", forecast.EstimateSource)
	}
}

func visibleModelForecast(report model.ResourceForecast, compareHosts bool) model.ResourceForecast {
	if !compareHosts {
		report.Configurations = nil
	}
	return report
}

func configuredForecastBuilder(context Context) (model.Builder, error) {
	quiet := context
	quiet.JSON = false
	return configuredModelBuilder(quiet, io.Discard)
}

func forecastComposeHost(context Context, builder model.Builder, compose model.Compose, report model.ResourceForecast) (model.HostForecast, error) {
	facts, err := host.Inspect()
	if err != nil {
		return unavailableHostForecast(err), nil
	}
	selection, err := builder.ResolveComposeBackend(context.Execution, compose)
	if err != nil {
		return unavailableHostForecastFor(facts.OS, facts.Architecture, err), nil
	}
	return model.AssessComposeHost(compose, report, selection.Execution, facts.MemoryBytes)
}

func forecastIndexHost(context Context, builder model.Builder, tokens int64, report model.ResourceForecast) (model.HostForecast, error) {
	facts, err := host.Inspect()
	if err != nil {
		return unavailableHostForecast(err), nil
	}
	selection, err := builder.ResolveIndexBackend(context.Execution, tokens)
	if err != nil {
		return unavailableHostForecastFor(facts.OS, facts.Architecture, err), nil
	}
	return model.AssessIndexHost(tokens, report, selection.Execution, facts.MemoryBytes)
}

func unavailableHostForecast(err error) model.HostForecast {
	return model.HostForecast{Reason: err.Error()}
}

func unavailableHostForecastFor(hostOS, architecture string, err error) model.HostForecast {
	return model.HostForecast{
		Reason:    err.Error(),
		Execution: training.Execution{Host: training.Host{OS: hostOS, Architecture: architecture}},
	}
}

func configuredForecastCalibration() ([]model.ForecastCalibration, error) {
	root, err := configuredModelRoot()
	if err != nil {
		return nil, err
	}
	return model.LoadForecastCalibration(root)
}

func hardwareMemory(bytes uint64) string {
	const gibibyte = uint64(1 << 30)
	if bytes%gibibyte == 0 {
		return fmt.Sprintf("%d GB", bytes/gibibyte)
	}
	return humanBytesUint(bytes)
}

func approximateDuration(seconds int64) string {
	if seconds < 0 {
		return "epoch-derived"
	}
	hours := float64(seconds) / float64(time.Hour/time.Second)
	if hours < 1 {
		return "under 1 hour"
	}
	if hours < 100 {
		value := int64(math.Round(hours))
		if value < 1 {
			value = 1
		}
		if value == 1 {
			return "1 hour"
		}
		return fmt.Sprintf("%d hours", value)
	}
	days := int64(math.Round(hours / 24))
	if days == 1 {
		return "1 day"
	}
	return fmt.Sprintf("%d days", days)
}

func runModelInit(context Context, args []string, stdout, stderr io.Writer) error {
	name, presetName := args[0], stringOption(context, "preset")
	preset, err := model.PresetByName(presetName)
	if err != nil {
		return err
	}
	builder, err := configuredModelBuilder(context, stderr)
	if err != nil {
		return err
	}
	inspection, err := builder.Initialize(name, preset.Architecture)
	if err != nil {
		return err
	}
	if context.JSON {
		advice, err := model.BuildAdvice(inspection, time.Now())
		if err != nil {
			return err
		}
		return writeJSON(stdout, struct {
			model.Inspection
			Advice model.Advice `json:"advice"`
		}{Inspection: inspection, Advice: advice})
	}
	fmt.Fprintf(stdout, "initialized model %s\n", name)
	fmt.Fprintf(stdout, "  preset        %s\n", preset.Name)
	fmt.Fprintf(stdout, "  location      %s\n", inspection.Path)
	fmt.Fprintf(stdout, "  model id      %s\n", shortModelHash(inspection.Model.ID))
	fmt.Fprintf(stdout, "  estimate      %s parameters, %s weights\n", humanIntegerUint(inspection.Model.Forecast.ApproximateParameters), humanBytesUint(inspection.Model.Forecast.ParameterBytes))
	return nil
}

func runModelPull(context Context, args []string, stdout, stderr io.Writer) error {
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	puller := model.Puller{Root: root, Client: &http.Client{}, Progress: func(progress model.PullProgress) {
		fmt.Fprintln(stderr, progress.Message)
	}}
	inspection, err := puller.Pull(context.Execution, args[0], args[1])
	if err != nil {
		return err
	}
	if context.JSON {
		return writeJSON(stdout, inspection)
	}
	fmt.Fprintf(stdout, "pulled model %s\n", inspection.Model.Name)
	fmt.Fprintf(stdout, "  location      %s\n", inspection.Path)
	fmt.Fprintf(stdout, "  model id      %s\n", shortModelHash(inspection.Model.ID))
	fmt.Fprintf(stdout, "  origin        %s@%s\n", inspection.Origin.Source.Repository, shortModelHash(inspection.Origin.Source.Revision))
	fmt.Fprintf(stdout, "  weights       %s\n", humanBytesUint(inspection.Model.Forecast.ParameterBytes))
	return nil
}

func runModelList(context Context, args []string, stdout, _ io.Writer) error {
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	models, err := model.List(root, args)
	if err != nil {
		return err
	}
	if context.JSON {
		return writeJSON(stdout, models)
	}
	if len(models) == 0 {
		return nil
	}
	table := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(table, "NAME\tSTATE\tPARAMETERS\tRUNS\tUPDATED (UTC)")
	for _, item := range models {
		state := "untrained"
		if item.State != "" {
			state = string(item.State)
		}
		fmt.Fprintf(table, "%s\t%s\t%s\t%s\t%s\n", item.Name, state, humanCount(int64(item.Parameters)), humanInteger(int64(item.Runs)), item.Updated)
	}
	return table.Flush()
}

func runModelSummary(context Context, args []string, stdout, _ io.Writer) error {
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	inspection, err := model.Inspect(root, args[0])
	if err != nil {
		return err
	}
	if context.JSON {
		return writeJSON(stdout, inspection)
	}
	state := "untrained"
	if current := model.State(inspection); current != "" {
		state = current
	}
	var consumed int64
	for _, run := range inspection.Runs {
		if run.Observation != nil {
			consumed += run.Observation.ConsumedTokens
		} else if run.Progress != nil {
			consumed += run.Progress.ConsumedTokens
		}
	}
	fmt.Fprintf(stdout, "NAME:          %s\n", inspection.Model.Name)
	fmt.Fprintf(stdout, "STATE:         %s\n", state)
	fmt.Fprintf(stdout, "MODEL ID:      %s\n", shortModelHash(inspection.Model.ID))
	fmt.Fprintf(stdout, "CREATED:       %s\n", inspection.Model.Created)
	fmt.Fprintf(stdout, "PARAMETERS:    %s\n", humanModelParameters(inspection.Model.Forecast.ApproximateParameters))
	fmt.Fprintf(stdout, "WEIGHTS:       %s\n", humanBytesUint(inspection.Model.Forecast.ParameterBytes))
	fmt.Fprintf(stdout, "RUNS:          %s\n", humanInteger(int64(len(inspection.Model.Runs))))
	fmt.Fprintf(stdout, "TOKENS:        %s\n", humanCount(consumed))
	fmt.Fprintf(stdout, "ARCHITECTURE:  %s %s, %s layers, width %s, %s/%s heads\n",
		shortModelHash(inspection.Model.ArchitectureSHA256), inspection.Model.Architecture.Family,
		humanIntegerUint(inspection.Model.Architecture.Layers), humanIntegerUint(inspection.Model.Architecture.HiddenSize),
		humanIntegerUint(inspection.Model.Architecture.AttentionHeads), humanIntegerUint(inspection.Model.Architecture.KeyValueHeads))
	fmt.Fprintf(stdout, "TOKENIZER:     %s@%s\n", inspection.Model.Architecture.Tokenizer.Name, inspection.Model.Architecture.Tokenizer.Revision)
	interaction := inspection.EffectiveInteraction()
	if interaction.Template != "" {
		label := interaction.Template
		if interaction.Tools {
			label += ", tools"
		}
		fmt.Fprintf(stdout, "INTERACTION:   %s\n", label)
	}
	if merge := originMerge(inspection); merge != nil {
		parents := make([]string, 0, len(merge.Parents))
		for _, parent := range merge.Parents {
			parents = append(parents, "weights "+parent.WeightsSHA256[:12])
		}
		fmt.Fprintf(stdout, "ORIGIN:        %s of %s (merge)\n", merge.Method, strings.Join(parents, ", "))
	} else if inspection.Origin != nil {
		fmt.Fprintf(stdout, "ORIGIN:        %s@%s (%s)\n", inspection.Origin.Source.Repository, shortModelHash(inspection.Origin.Source.Revision), inspection.Origin.Source.Provider)
	}
	for position, pin := range inspection.Model.Runs {
		tokens := int64(0)
		simulated := ""
		detail := ""
		if position < len(inspection.Runs) && inspection.Runs[position].Observation != nil {
			tokens = inspection.Runs[position].Observation.ConsumedTokens
			if inspection.Runs[position].Observation.Simulated {
				simulated = ", simulated"
			}
		} else if position < len(inspection.Runs) && inspection.Runs[position].Progress != nil {
			run := inspection.Runs[position]
			tokens = run.Progress.ConsumedTokens
			if len(run.Progress.Checkpoints) > 0 {
				detail = fmt.Sprintf(", checkpoint step %s", humanInteger(run.Progress.Checkpoints[len(run.Progress.Checkpoints)-1].Step))
			}
			if len(run.Attempts) > 1 {
				detail += fmt.Sprintf(", %s attempts", humanInteger(int64(len(run.Attempts))))
			}
		}
		fmt.Fprintf(stdout, "RUN %04d:      %-16s %-11s %s tokens%s%s\n", pin.Ordinal, pin.Stage, pin.State, humanCount(tokens), simulated, detail)
		if position < len(inspection.RunBOMs) {
			bom := inspection.RunBOMs[position]
			for _, description := range training.DescribeParallelism(bom.Execution.Parallelism, bom.Parameters.BatchSize) {
				fmt.Fprintf(stdout, "  PARALLELISM: %s\n", description)
			}
		}
		if position < len(inspection.Runs) && inspection.Runs[position].Observation != nil {
			observation := inspection.Runs[position].Observation
			if len(observation.Evaluations) > 0 {
				initial := observation.Evaluations[0].Metrics["heldout_loss"]
				finalMetrics := observation.Evaluations[len(observation.Evaluations)-1].Metrics
				best := initial
				for _, evaluation := range observation.Evaluations {
					if loss, ok := evaluation.Metrics["heldout_loss"]; ok && loss < best {
						best = loss
					}
				}
				fmt.Fprintf(stdout, "  EVALUATION:  held-out loss initial %.4f, best %.4f, last step %.4f", initial, best, finalMetrics["heldout_loss"])
				artifactMetrics := finalMetrics
				if selected := observation.SelectedCheckpoint; selected != nil {
					fmt.Fprintf(stdout, "; selected step %s at %.4f", humanInteger(selected.Step), selected.Value)
					for _, evaluation := range observation.Evaluations {
						if evaluation.Step == selected.Step {
							artifactMetrics = evaluation.Metrics
							break
						}
					}
				}
				if artifactLoss, ok := artifactMetrics["artifact_heldout_loss"]; ok {
					fmt.Fprintf(stdout, "; reloaded artifact %.4f", artifactLoss)
				}
				fmt.Fprintln(stdout)
			}
			for _, item := range observation.Consumption {
				fmt.Fprintf(stdout, "  CORPUS:      %-40s %s token targets\n", item.Corpus, humanCount(item.TokenTargets))
			}
		}
		if position < len(inspection.BOM.Runs) {
			runDirectory := filepath.Dir(filepath.FromSlash(inspection.BOM.Runs[position].RunBOM))
			fmt.Fprintf(stdout, "  TELEMETRY:   %s\n", filepath.Join(inspection.Path, runDirectory, model.TelemetryFilename))
		}
	}
	advice, err := model.BuildAdvice(inspection, time.Now())
	if err != nil {
		return err
	}
	fmt.Fprintf(stdout, "ADVICE:        %s — %s\n", advice.Action, advice.Summary)
	for _, finding := range advice.Findings {
		fmt.Fprintf(stdout, "  - %s\n", finding)
	}
	return nil
}

func runModelBOM(context Context, args []string, stdout, stderr io.Writer) error {
	options, err := cobraModelBOMOptions(context, args)
	if err != nil {
		return err
	}
	if options.Format == "eu-gpai" {
		return runModelEUGPAIBOM(context, options, stdout, stderr)
	}
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	inspection, err := model.Inspect(root, options.Model)
	if err != nil {
		return err
	}
	if options.Output == "" {
		return writeJSON(stdout, inspection.BOM)
	}
	output, err := filepath.Abs(options.Output)
	if err != nil {
		return err
	}
	flags := os.O_CREATE | os.O_EXCL | os.O_WRONLY
	if options.Force {
		flags = os.O_CREATE | os.O_TRUNC | os.O_WRONLY
	}
	file, err := os.OpenFile(output, flags, 0o644)
	if err != nil {
		return err
	}
	if err := writeJSON(file, inspection.BOM); err != nil {
		_ = file.Close()
		_ = os.Remove(output)
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	if context.JSON {
		return writeJSON(stdout, struct {
			Output string `json:"output"`
		}{output})
	}
	fmt.Fprintf(stdout, "wrote model OpenWALDO BOM to %s\n", output)
	return nil
}

func runModelTrain(context Context, args []string, stdout, stderr io.Writer) error {
	if boolOption(context, "evaluate-only") {
		return runModelEvaluate(context, args, stdout, stderr)
	}
	hostfilePath := strings.TrimSpace(stringOption(context, "hostfile"))
	if hostfilePath != "" || strings.TrimSpace(os.Getenv("MULTINODE_HOSTLIST_NOSLOTS")) != "" {
		return runModelTrainHostfile(context, args, hostfilePath, stdout, stderr)
	}
	if context.Command != nil && context.Command.Flags().Changed("rendezvous-port") {
		return fmt.Errorf("--rendezvous-port requires --hostfile")
	}
	cluster, err := trainingClusterFromFlags(context, 0)
	if err != nil {
		return err
	}
	return runModelTrainWithCluster(context, args, cluster, nil, stdout, stderr)
}

func runModelTrainWithCluster(context Context, args []string, cluster training.Cluster, handoff *model.MultiNodeHandoff, stdout, stderr io.Writer) error {
	name, inputs := args[0], args[1:]
	composePath, err := trainingComposeInput(inputs)
	if err != nil {
		return err
	}
	if composePath != "" {
		if context.Command != nil && context.Command.Flags().Changed("epochs") {
			return fmt.Errorf("--epochs cannot be used with compose %q; set each stage budget in the compose file", composePath)
		}
		for _, flag := range []string{"batch-size", "learning-rate", "seed"} {
			if context.Command != nil && context.Command.Flags().Changed(flag) {
				return fmt.Errorf("--%s cannot be used with compose %q; compose stages define their own parameters", flag, composePath)
			}
		}
		return runModelComposeTrainingWithHandoff(context, name, composePath, cluster, handoff, stdout, stderr)
	}
	epochs := int64Option(context, "epochs")
	if epochs < 1 || epochs > 1_000_000 {
		return fmt.Errorf("--epochs must be an integer in 1..1000000")
	}
	batch := int64Option(context, "batch-size")
	if batch < 1 || batch > 1_000_000 {
		return fmt.Errorf("--batch-size must be an integer in 1..1000000")
	}
	if err := validateDistributedBatchSize("training", batch, 1, cluster.WorldSize); err != nil {
		return err
	}
	learningRate := float64Option(context, "learning-rate")
	if learningRate <= 0 || math.IsNaN(learningRate) || learningRate > 1 {
		return fmt.Errorf("--learning-rate must be a positive number no greater than 1")
	}
	seed := uint64Option(context, "seed")
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	exists, err := model.Exists(root, name)
	if err != nil {
		return err
	}
	if !exists {
		return fmt.Errorf("model %q does not exist; train it from a compose file or initialize it with waldo model init", name)
	}
	inspection, err := model.Inspect(root, name)
	if err != nil {
		return err
	}
	builder, err := configuredModelBuilderForCluster(context, stderr, cluster)
	if err != nil {
		return err
	}
	if handoff != nil {
		builder.MultiNode = *handoff
	}
	if err := builder.CheckBackend(context.Execution, inspection.Model.Architecture, []string{"causal-language-modeling"}); err != nil {
		return err
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		return err
	}
	builder.PreparedCacheDirectory = filepath.Join(cache.Scratch(), "prepared")
	builder.PreparedCacheMaxBytes = cache.MaxBytes()
	stage, err := prepareDefaultTrainingStage(context, inspection, inputs, epochs, batch, learningRate, seed, boolOption(context, "audit"), cache, stderr)
	if err != nil {
		return err
	}
	result, err := builder.Train(context.Execution, name, stage)
	if err != nil {
		return err
	}
	if _, err := cache.PurgeUsed(); err != nil {
		return fmt.Errorf("purge successful training scratch: %w", err)
	}
	return writeModelMutationResult(context, stdout, result, "trained")
}

func trainingComposeInput(inputs []string) (string, error) {
	var composePath string
	for _, input := range inputs {
		isCompose, err := model.IsComposeFile(input)
		if err != nil {
			return "", err
		}
		if !isCompose {
			continue
		}
		if len(inputs) != 1 {
			return "", fmt.Errorf("compose file %q must be the only training input", input)
		}
		composePath = input
	}
	return composePath, nil
}

var validRunLabel = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

func trainingClusterFromFlags(commandContext Context, nodeRank int) (training.Cluster, error) {
	nodes := intOption(commandContext, "nodes")
	if nodes < 1 {
		return training.Cluster{}, fmt.Errorf("--nodes must be an integer greater than or equal to 1")
	}
	cluster := training.Cluster{
		Nodes:        nodes,
		NodeRank:     nodeRank,
		Rendezvous:   strings.TrimSpace(stringOption(commandContext, "rendezvous")),
		RendezvousID: strings.TrimSpace(stringOption(commandContext, "rendezvous-id")),
	}
	if nodes == 1 && (cluster.Rendezvous != "" || cluster.RendezvousID != "") {
		return training.Cluster{}, fmt.Errorf("--rendezvous and --rendezvous-id require --nodes greater than 1; they would be silently ignored on a single-node run")
	}
	if nodes > 1 {
		if cluster.Rendezvous == "" || cluster.RendezvousID == "" {
			return training.Cluster{}, fmt.Errorf("multi-node training requires --rendezvous host:port and --rendezvous-id")
		}
		if _, _, err := net.SplitHostPort(cluster.Rendezvous); err != nil {
			return training.Cluster{}, fmt.Errorf("--rendezvous %q must be host:port: %w", cluster.Rendezvous, err)
		}
		if !validRunLabel.MatchString(cluster.RendezvousID) {
			return training.Cluster{}, fmt.Errorf("--rendezvous-id %q must start with a letter or digit and contain only letters, digits, '.', '_', and '-'; it names the shared plan path on every node", cluster.RendezvousID)
		}
	}
	interfaceOverride := commandContext.Command != nil && commandContext.Command.Flags().Lookup("nccl-interface") != nil && commandContext.Command.Flags().Changed("nccl-interface")
	hcaOverride := commandContext.Command != nil && commandContext.Command.Flags().Lookup("nccl-hca") != nil && commandContext.Command.Flags().Changed("nccl-hca")
	gdrOverride := commandContext.Command != nil && commandContext.Command.Flags().Lookup("nccl-gdr-level") != nil && commandContext.Command.Flags().Changed("nccl-gdr-level")
	if !interfaceOverride || !hcaOverride || !gdrOverride {
		configuration, err := config.Load()
		if err != nil {
			return training.Cluster{}, err
		}
		cluster.Interface = configuration.Model.NCCLInterface
		cluster.HCA = configuration.Model.NCCLHCA
		cluster.GDRLevel = configuration.Model.NCCLGDRLevel
	}
	if interfaceOverride {
		cluster.Interface = strings.TrimSpace(stringOption(commandContext, "nccl-interface"))
	}
	if hcaOverride {
		cluster.HCA = strings.TrimSpace(stringOption(commandContext, "nccl-hca"))
	}
	if gdrOverride {
		cluster.GDRLevel = strings.ToLower(strings.TrimSpace(stringOption(commandContext, "nccl-gdr-level")))
	}
	if err := config.ValidateNCCLGDRLevel(cluster.GDRLevel); err != nil {
		return training.Cluster{}, err
	}
	return cluster, nil
}

func runModelTrainWorker(commandContext Context, _ []string, stdout, stderr io.Writer) error {
	nodeRank := intOption(commandContext, "node-rank")
	cluster, err := trainingClusterFromFlags(commandContext, nodeRank)
	if err != nil {
		return err
	}
	if cluster.Nodes < 2 {
		return fmt.Errorf("model train-worker requires --nodes greater than 1")
	}
	if nodeRank < 1 || nodeRank >= cluster.Nodes {
		return fmt.Errorf("--node-rank must be in 1..%d for a %d-node run", cluster.Nodes-1, cluster.Nodes)
	}
	planWaitValue := strings.TrimSpace(stringOption(commandContext, "plan-wait"))
	planWait, err := time.ParseDuration(planWaitValue)
	if err != nil {
		return fmt.Errorf("--plan-wait %q must be a Go duration such as 30m: %w", planWaitValue, err)
	}
	if planWait <= 0 {
		return fmt.Errorf("--plan-wait %q must be a positive duration such as 30m", planWaitValue)
	}
	capabilities, err := training.InspectTorchTitanHost(commandContext.Execution)
	if err != nil {
		return fmt.Errorf("secondary training preflight: %w", err)
	}
	if err := training.ValidateTorchTitanHostConfiguration(capabilities, cluster); err != nil {
		return fmt.Errorf("secondary training preflight: %w", err)
	}
	if boolOption(commandContext, "check") {
		if err := checkTrainingRendezvous(commandContext.Execution, cluster.Rendezvous); err != nil {
			return fmt.Errorf("secondary training preflight: %w", err)
		}
		return writeJSON(stdout, capabilities)
	}
	if boolOption(commandContext, "plan-stdin") {
		scratch := strings.TrimSpace(stringOption(commandContext, "scratch"))
		if scratch == "" || !filepath.IsAbs(scratch) {
			return fmt.Errorf("launcher-managed train-worker requires an absolute --scratch path")
		}
		cache, err := launcherWorkerCache(commandContext)
		if err != nil {
			return err
		}
		if err := cache.EnsureScratch(); err != nil {
			return fmt.Errorf("prepare launcher-managed node-local cache: %w", err)
		}
		if err := os.MkdirAll(scratch, 0o700); err != nil {
			return fmt.Errorf("create launcher-managed scratch: %w", err)
		}
		defer os.RemoveAll(scratch)
		return runSecondaryStreamPlans(commandContext, cluster, scratch, cache, commandContext.Command.InOrStdin(), stdout, stderr)
	}
	configuration, err := config.Load()
	if err != nil {
		return err
	}
	modelRoot, err := config.EffectiveModelRoot(configuration)
	if err != nil {
		return err
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		return err
	}
	// The cache owns the scratch root, including its mode.
	if err := cache.EnsureScratch(); err != nil {
		return err
	}
	scratch := filepath.Join(cache.Scratch(), "train-worker", cluster.RendezvousID, fmt.Sprintf("node-%d", cluster.NodeRank))
	if err := os.MkdirAll(scratch, 0o700); err != nil {
		return err
	}
	defer os.RemoveAll(scratch)
	run := func(runCluster training.Cluster, request training.Request) error {
		return training.RunSecondaryTorchTitan(commandContext.Execution, runCluster, request)
	}
	if err := runSecondaryStages(commandContext, cluster, modelRoot, scratch, cache, planWait, run, stdout, stderr); err != nil {
		return err
	}
	if _, err := cache.PurgeUsed(); err != nil {
		return fmt.Errorf("purge successful secondary training cache: %w", err)
	}
	return nil
}

func runSecondaryStages(commandContext Context, cluster training.Cluster, modelRoot, scratch string, cache *lookaside.Cache, planWait time.Duration, run func(training.Cluster, training.Request) error, stdout, stderr io.Writer) error {
	lastRunID := ""
	for {
		fmt.Fprintf(stderr, "node %d/%d awaiting the primary node's training plan (rendezvous id %s)\n", cluster.NodeRank, cluster.Nodes, cluster.RendezvousID)
		plan, err := awaitMultiNodePlan(commandContext.Execution, modelRoot, cluster.RendezvousID, planWait, lastRunID, stderr)
		if err != nil {
			return err
		}
		if plan.Nodes != cluster.Nodes {
			return fmt.Errorf("primary published a %d-node run but this worker was started with --nodes %d; every node must agree on the topology", plan.Nodes, cluster.Nodes)
		}
		stageScratch := filepath.Join(scratch, plan.RunID)
		if err := os.MkdirAll(stageScratch, 0o700); err != nil {
			return err
		}
		request, err := secondaryTrainingRequest(commandContext, plan, modelRoot, cache, stageScratch, stderr)
		if err != nil {
			return err
		}
		request.DataNodeRank = cluster.NodeRank
		fmt.Fprintf(stderr, "joining rendezvous %s as node %d of %d for stage %d/%d\n", cluster.Rendezvous, cluster.NodeRank, cluster.Nodes, plan.StageOrdinal, plan.StageCount)
		if err := run(cluster, request); err != nil {
			return err
		}
		_ = os.RemoveAll(stageScratch)
		lastRunID = plan.RunID
		if plan.StageOrdinal == plan.StageCount {
			fmt.Fprintln(stdout, "secondary node completed")
			return nil
		}
		fmt.Fprintf(stderr, "stage %d/%d complete; awaiting the next stage plan\n", plan.StageOrdinal, plan.StageCount)
	}
}

func launcherWorkerCache(commandContext Context) (*lookaside.Cache, error) {
	root := strings.TrimSpace(stringOption(commandContext, "cache-root"))
	scratch := strings.TrimSpace(stringOption(commandContext, "cache-scratch"))
	maxBytes := int64Option(commandContext, "cache-max-bytes")
	if root == "" || !filepath.IsAbs(root) {
		return nil, fmt.Errorf("launcher-managed train-worker requires an absolute --cache-root path")
	}
	if scratch == "" || !filepath.IsAbs(scratch) {
		return nil, fmt.Errorf("launcher-managed train-worker requires an absolute --cache-scratch path")
	}
	if maxBytes < 1 {
		return nil, fmt.Errorf("launcher-managed train-worker requires --cache-max-bytes greater than zero")
	}
	cache, err := lookaside.NewCache(root, nil,
		lookaside.WithMirrors(stringArrayOption(commandContext, "cache-mirror")),
		lookaside.WithPersistentStorage(scratch, maxBytes),
		lookaside.WithCompletedRetention(boolOption(commandContext, "cache-retain-completed")),
	)
	if err != nil {
		return nil, fmt.Errorf("configure launcher-managed node-local cache: %w", err)
	}
	return cache, nil
}

func runSecondaryStreamPlans(commandContext Context, cluster training.Cluster, scratch string, cache *lookaside.Cache, input io.Reader, stdout, stderr io.Writer) error {
	prepare := func(ctx stdcontext.Context, cluster training.Cluster) error {
		if err := training.CheckSecondaryTorchTitan(ctx, cluster); err != nil {
			return err
		}
		return checkTrainingRendezvous(ctx, cluster.Rendezvous)
	}
	return runSecondaryStreamPlansWithRunner(commandContext, cluster, scratch, cache, input, prepare, training.RunSecondaryTorchTitan, stdout, stderr)
}

func runSecondaryStreamPlansWithRunner(commandContext Context, cluster training.Cluster, scratch string, cache *lookaside.Cache, input io.Reader, prepare func(stdcontext.Context, training.Cluster) error, run func(stdcontext.Context, training.Cluster, training.Request) error, stdout, stderr io.Writer) error {
	decoder := json.NewDecoder(input)
	lastRunID := ""
	for {
		var plan model.MultiNodePlan
		if err := decoder.Decode(&plan); err != nil {
			if errors.Is(err, io.EOF) {
				if lastRunID == "" {
					// The primary can discover after cluster preflight that every
					// selected corpus was already completed. Closing the stream
					// before publishing a stage is a successful no-op, not a
					// truncated training transaction.
					return nil
				}
				return fmt.Errorf("launcher plan stream ended before the final stage")
			}
			return fmt.Errorf("read launcher training plan: %w", err)
		}
		if err := validateStreamedMultiNodePlan(plan, cluster, lastRunID); err != nil {
			return err
		}
		stageScratch := filepath.Join(scratch, plan.RunID)
		if err := os.MkdirAll(stageScratch, 0o700); err != nil {
			return err
		}
		var request training.Request
		var err error
		if plan.Parallelism.DataPlane == training.DataPlaneNodeLocal {
			if cache == nil {
				return fmt.Errorf("launcher node-local plan requires a configured cache")
			}
			request, err = secondaryNodeLocalRequest(commandContext, plan, cache, stageScratch, stderr, secondaryStreamInitialization)
		} else {
			request, err = secondaryStreamRequest(plan, stageScratch)
		}
		if err != nil {
			return err
		}
		request.DataNodeRank = cluster.NodeRank
		if prepare != nil {
			if err := prepare(commandContext.Execution, cluster); err != nil {
				return fmt.Errorf("stage %d/%d secondary readiness: %w", plan.StageOrdinal, plan.StageCount, err)
			}
		}
		if err := json.NewEncoder(stdout).Encode(hostfileStageReady{
			Kind: hostfileStageReadyKind, Schema: 1,
			RunID: plan.RunID, Stage: plan.Stage,
			StageOrdinal: plan.StageOrdinal, StageCount: plan.StageCount,
		}); err != nil {
			return fmt.Errorf("acknowledge launcher stage %d/%d: %w", plan.StageOrdinal, plan.StageCount, err)
		}
		fmt.Fprintf(stderr, "joining rendezvous %s as node %d of %d for stage %d/%d\n", cluster.Rendezvous, cluster.NodeRank, cluster.Nodes, plan.StageOrdinal, plan.StageCount)
		if err := run(commandContext.Execution, cluster, request); err != nil {
			return err
		}
		_ = os.RemoveAll(stageScratch)
		lastRunID = plan.RunID
		if plan.StageOrdinal == plan.StageCount {
			fmt.Fprintln(stderr, "secondary node completed")
			return nil
		}
		fmt.Fprintf(stderr, "stage %d/%d complete; awaiting the next launcher plan\n", plan.StageOrdinal, plan.StageCount)
	}
}

func validateStreamedMultiNodePlan(plan model.MultiNodePlan, cluster training.Cluster, previousRunID string) error {
	if plan.Kind != model.MultiNodePlanKind || plan.Schema != model.MultiNodePlanSchema {
		return fmt.Errorf("launcher sent unsupported multi-node plan %q schema %d", plan.Kind, plan.Schema)
	}
	if plan.Nodes != cluster.Nodes {
		return fmt.Errorf("launcher plan declares %d nodes, worker expects %d", plan.Nodes, cluster.Nodes)
	}
	if plan.StageOrdinal < 1 || plan.StageCount < plan.StageOrdinal {
		return fmt.Errorf("launcher plan has invalid stage accounting %d/%d", plan.StageOrdinal, plan.StageCount)
	}
	if !validRunLabel.MatchString(plan.RunID) || plan.RunID == previousRunID {
		return fmt.Errorf("launcher plan has invalid or repeated run id %q", plan.RunID)
	}
	return nil
}

func secondaryStreamRequest(plan model.MultiNodePlan, scratch string) (training.Request, error) {
	if plan.EvaluationSet == nil {
		return training.Request{}, fmt.Errorf("launcher plan carries no held-out split")
	}
	var architecture model.Architecture
	if err := json.Unmarshal(plan.Architecture, &architecture); err != nil {
		return training.Request{}, fmt.Errorf("decode launcher plan architecture: %w", err)
	}
	tokenizer, _, err := architecture.ResolveTokenizer()
	if err != nil {
		return training.Request{}, fmt.Errorf("resolve launcher plan tokenizer: %w", err)
	}
	resume, err := secondaryResume(plan)
	if err != nil {
		return training.Request{}, err
	}
	return training.Request{
		ModelID: plan.ModelID, RunBOMSHA256: plan.RunBOMSHA256, RunID: plan.RunID, Stage: plan.Stage, Objective: plan.Objective,
		Conversation: plan.Conversation, ArchitectureSHA256: plan.ArchitectureSHA256,
		Architecture: plan.Architecture, Parameters: plan.Parameters,
		Parallelism:   plan.Parallelism,
		EvaluationSet: *plan.EvaluationSet, Tokenizer: tokenizer,
		Resume:            resume,
		ArtifactDirectory: scratch, ArtifactPrefix: "artifacts",
	}, nil
}

func secondaryResume(plan model.MultiNodePlan) (*training.ResumePoint, error) {
	if plan.Resume == nil {
		if len(plan.ResumePaths) != 0 {
			return nil, fmt.Errorf("launcher plan carries checkpoint paths without a resume point")
		}
		return nil, nil
	}
	if len(plan.ResumePaths) != len(plan.Resume.Checkpoint.Artifacts) || len(plan.ResumePaths) == 0 {
		return nil, fmt.Errorf("launcher plan resume point has %d artifacts but %d staged paths", len(plan.Resume.Checkpoint.Artifacts), len(plan.ResumePaths))
	}
	resume := *plan.Resume
	resume.Paths = append([]string(nil), plan.ResumePaths...)
	for index, artifact := range resume.Checkpoint.Artifacts {
		if err := model.VerifyArtifactFile(resume.Paths[index], artifact); err != nil {
			return nil, fmt.Errorf("verify staged checkpoint: %w", err)
		}
	}
	return &resume, nil
}

func awaitMultiNodePlan(ctx stdcontext.Context, modelRoot, rendezvousID string, wait time.Duration, skipRunID string, progress io.Writer) (model.MultiNodePlan, error) {
	path := model.MultiNodePlanPath(modelRoot, rendezvousID)
	const poll = time.Second
	deadline := time.Now().Add(wait)
	announced := false
	announcedStale := false
	for {
		data, readErr := os.ReadFile(path)
		if readErr == nil {
			var plan model.MultiNodePlan
			if err := json.Unmarshal(data, &plan); err != nil {
				return model.MultiNodePlan{}, fmt.Errorf("decode multi-node plan %s: %w", path, err)
			}
			if plan.Kind != model.MultiNodePlanKind {
				return model.MultiNodePlan{}, fmt.Errorf("multi-node plan %s has kind %q, expected %q", path, plan.Kind, model.MultiNodePlanKind)
			}
			if plan.Schema != model.MultiNodePlanSchema {
				return model.MultiNodePlan{}, fmt.Errorf("multi-node plan %s has schema %d; this build supports %d — run the same waldo build on every node", path, plan.Schema, model.MultiNodePlanSchema)
			}
			if skipRunID != "" && plan.RunID == skipRunID {
				if !announcedStale {
					fmt.Fprintf(progress, "  previous stage's plan is still on disk; awaiting the next stage\n")
					announcedStale = true
				}
			} else {
				if plan.StageOrdinal < 1 || plan.StageCount < plan.StageOrdinal {
					return model.MultiNodePlan{}, fmt.Errorf("multi-node plan %s has stage accounting %d/%d; run the same waldo build on every node", path, plan.StageOrdinal, plan.StageCount)
				}
				if !validRunLabel.MatchString(plan.RunID) {
					return model.MultiNodePlan{}, fmt.Errorf("multi-node plan %s has run id %q, which is not a safe path component", path, plan.RunID)
				}
				return plan, nil
			}
		} else if !errors.Is(readErr, os.ErrNotExist) {
			return model.MultiNodePlan{}, fmt.Errorf("read multi-node plan %s: %w", path, readErr)
		} else if !announced {
			fmt.Fprintf(progress, "  plan not published yet; polling %s\n", path)
			announced = true
		}
		if time.Now().After(deadline) {
			return model.MultiNodePlan{}, fmt.Errorf("primary node did not publish a multi-node plan for rendezvous id %s at %s within %s; check that every node uses the same --rendezvous-id and model root, and that the primary is still running — a primary that failed or finished removes its plan and publishes nothing further", rendezvousID, path, wait)
		}
		select {
		case <-ctx.Done():
			return model.MultiNodePlan{}, ctx.Err()
		case <-time.After(poll):
		}
	}
}

func secondaryTrainingRequest(commandContext Context, plan model.MultiNodePlan, modelRoot string, cache *lookaside.Cache, scratch string, progress io.Writer) (training.Request, error) {
	return secondaryNodeLocalRequest(commandContext, plan, cache, scratch, progress, func(plan model.MultiNodePlan) (*training.Initialization, error) {
		return secondaryInitialization(plan, modelRoot)
	})
}

func secondaryNodeLocalRequest(commandContext Context, plan model.MultiNodePlan, cache *lookaside.Cache, scratch string, progress io.Writer, resolveInitialization func(model.MultiNodePlan) (*training.Initialization, error)) (training.Request, error) {
	fmt.Fprintf(progress, "  materializing %s shards for run %s\n", humanInteger(plan.CorpusBOM.Totals.Shards), plan.RunID)
	materialized, err := corpus.Materialize(commandContext.Execution, plan.CorpusBOM, cache, modelMaterializeProgressPrinter(progress))
	if err != nil {
		return training.Request{}, err
	}
	inputs := verifiedTrainingInputs(materialized, plan.CorpusBOM)
	if len(inputs) == 0 {
		return training.Request{}, fmt.Errorf("primary plan resolved no verified shard inputs")
	}
	var architecture model.Architecture
	if err := json.Unmarshal(plan.Architecture, &architecture); err != nil {
		return training.Request{}, fmt.Errorf("decode primary plan architecture: %w", err)
	}
	tokenizerSpec, codec, err := architecture.ResolveTokenizer()
	if err != nil {
		return training.Request{}, fmt.Errorf("resolve primary plan tokenizer: %w", err)
	}
	partition, err := training.NewRecordPartitionContextWithTransform(commandContext.Execution, inputs, plan.Parameters, codec, plan.Objective, plan.Conversation, nil)
	if err != nil {
		return training.Request{}, fmt.Errorf("reselect held-out evaluation split: %w", err)
	}
	if plan.EvaluationSet == nil {
		return training.Request{}, fmt.Errorf("multi-node plan carries no held-out split to verify against; nodes could train on divergent data")
	}
	if partition.Evaluation.SHA256 != plan.EvaluationSet.SHA256 {
		return training.Request{}, fmt.Errorf("secondary held-out split %s does not match the primary's %s; nodes would train on divergent data", partition.Evaluation.SHA256, plan.EvaluationSet.SHA256)
	}
	records, err := partition.TrainingRecords()
	if err != nil {
		return training.Request{}, err
	}
	initialization, err := resolveInitialization(plan)
	if err != nil {
		return training.Request{}, err
	}
	resume, err := secondaryResume(plan)
	if err != nil {
		return training.Request{}, err
	}
	return training.Request{
		ModelID: plan.ModelID, RunBOMSHA256: plan.RunBOMSHA256, RunID: plan.RunID, Stage: plan.Stage, Objective: plan.Objective,
		Conversation:       plan.Conversation,
		ArchitectureSHA256: plan.ArchitectureSHA256, Architecture: plan.Architecture,
		Parameters: plan.Parameters, BOM: plan.CorpusBOM, Inputs: inputs, Records: records, EvaluationRecords: partition.EvaluationRecords(),
		Parallelism:   plan.Parallelism,
		EvaluationSet: model.EvaluationSetValue(plan.EvaluationSet), Initialization: initialization, Resume: resume,
		Tokenizer:         tokenizerSpec,
		ArtifactDirectory: scratch, ArtifactPrefix: "artifacts",
		PreparedCacheDirectory: filepath.Join(cache.Scratch(), "prepared"),
		PreparedCacheMaxBytes:  cache.MaxBytes(),
	}, nil
}

func secondaryStreamInitialization(plan model.MultiNodePlan) (*training.Initialization, error) {
	if plan.Initialization == nil {
		if plan.InitializationPath != "" {
			return nil, fmt.Errorf("launcher plan carries an initialization path without initialization weights")
		}
		return nil, nil
	}
	if plan.InitializationPath == "" || !filepath.IsAbs(plan.InitializationPath) {
		return nil, fmt.Errorf("launcher plan carries initialization weights without an absolute staged path")
	}
	if err := model.VerifyArtifactFile(plan.InitializationPath, plan.Initialization.Artifact); err != nil {
		return nil, fmt.Errorf("verify launcher-staged initialization weights: %w", err)
	}
	initialization := *plan.Initialization
	initialization.Path = plan.InitializationPath
	return &initialization, nil
}

func secondaryInitialization(plan model.MultiNodePlan, modelRoot string) (*training.Initialization, error) {
	if plan.Initialization == nil {
		if plan.InitializationPath != "" {
			return nil, fmt.Errorf("plan carries an initialization path without initialization weights; run the same waldo build on every node")
		}
		return nil, nil
	}
	if plan.InitializationPath == "" {
		return nil, fmt.Errorf("plan carries initialization weights without a portable path; run the same waldo build on every node")
	}
	relative := filepath.FromSlash(plan.InitializationPath)
	if !filepath.IsLocal(relative) {
		return nil, fmt.Errorf("plan initialization path %q escapes the model root", plan.InitializationPath)
	}
	path := filepath.Join(modelRoot, relative)
	if err := model.VerifyArtifactFile(path, plan.Initialization.Artifact); err != nil {
		return nil, fmt.Errorf("verify initialization weights on this node's model root: %w", err)
	}
	initialization := *plan.Initialization
	initialization.Path = path
	return &initialization, nil
}

func looksLikeIndexPath(value string) bool {
	return value == "." || value == ".." || value == "~" || strings.ContainsAny(value, `/\\`)
}

func runModelComposeTraining(context Context, name, path string, cluster training.Cluster, stdout, stderr io.Writer) error {
	return runModelComposeTrainingWithHandoff(context, name, path, cluster, nil, stdout, stderr)
}

// runCompletedComposeNoop resolves only enough local model state to prove that
// an exact compose has already completed. Hostfile training calls this before
// probing or staging remote hosts so a verified no-op has no cluster side
// effects. Any pending or runnable compose continues through the normal path.
func runCompletedComposeNoop(context Context, args []string, stdout, stderr io.Writer) (bool, error) {
	composePath, err := trainingComposeInput(args[1:])
	if err != nil || composePath == "" {
		return false, err
	}
	compose, composePath, err := model.LoadCompose(composePath)
	if err != nil {
		return false, err
	}
	if compose.Architecture.HasUnresolvedTokenizerTraining() {
		return false, nil
	}
	builder, err := configuredModelBuilder(context, io.Discard)
	if err != nil {
		return false, err
	}
	name := args[0]
	compose, err = builder.ResolveCompose(context.Execution, name, compose, true)
	if err != nil {
		return false, err
	}
	if err := builder.CheckComposeTarget(name, compose); err != nil {
		return false, err
	}
	pending, err := model.HasPendingCompose(builder.Root, name)
	if err != nil || pending {
		return false, err
	}
	exists, err := model.Exists(builder.Root, name)
	if err != nil || !exists {
		return false, err
	}
	inspection, err := model.Inspect(builder.Root, name)
	if err != nil {
		return false, err
	}
	filtered, skipped := model.SkipCompletedCorpora(compose, inspection)
	if len(filtered.Stages) != 0 {
		return false, nil
	}
	return finishCompletedComposeNoop(context, name, composePath, compose, inspection, skipped, stdout, stderr)
}

// completesWithoutCompose reports whether a request with no stages left can
// finish as a verified no-op. A pending merge-only compose cannot: only
// Compose finishes its transaction.
func completesWithoutCompose(pending bool, compose model.Compose) bool {
	return !pending || compose.Base == nil || len(compose.Base.Merge) == 0
}

func finishCompletedComposeNoop(context Context, name, composePath string, requested model.Compose, inspection model.Inspection, skipped []model.SkippedCorpus, stdout, stderr io.Writer) (bool, error) {
	for _, selected := range skipped {
		fmt.Fprintf(stderr, "preflight/%s          skipped %s (already completed by this model)\n", selected.Stage, selected.Path)
	}
	completed, err := model.ComposeCompleted(requested, inspection)
	if err != nil {
		return false, err
	}
	if !completed && len(requested.Stages) == 0 {
		return false, fmt.Errorf("model %q is no longer the merge compose %q describes; it has trained since, or was built from another base — use a new model name for this compose", name, composePath)
	}
	if !completed {
		return false, fmt.Errorf("model %q previously trained every selected corpus path, but its completed run BOMs do not match compose %q; WALDO will not treat changed stages, filters, order, or training parameters as completed — use a new model name for this compose", name, composePath)
	}
	if err := model.VerifyCompletedCompose(requested, inspection); err != nil {
		return false, fmt.Errorf("verify completed model artifacts: %w", err)
	}
	if err := model.PersistCompletedCompose(inspection.Path, requested, filepath.Base(composePath)); err != nil {
		return false, fmt.Errorf("persist verified completed compose: %w", err)
	}
	if context.JSON {
		return true, writeJSON(stdout, struct {
			Compose string                `json:"compose"`
			Result  model.Inspection      `json:"result"`
			Skipped []model.SkippedCorpus `json:"skipped"`
		}{Compose: composePath, Result: inspection, Skipped: skipped})
	}
	if len(requested.Stages) == 0 {
		fmt.Fprintf(stdout, "model %s unchanged; verified it is still the merge compose %s describes\n", name, composePath)
		return true, nil
	}
	fmt.Fprintf(stdout, "model %s unchanged; verified all %d stages of compose %s were already completed\n", name, len(requested.Stages), composePath)
	return true, nil
}

func runModelComposeTrainingWithHandoff(context Context, name, path string, cluster training.Cluster, handoff *model.MultiNodeHandoff, stdout, stderr io.Writer) error {
	compose, composePath, err := model.LoadCompose(path)
	if err != nil {
		return err
	}
	builder, err := configuredModelBuilderForCluster(context, stderr, cluster)
	if err != nil {
		return err
	}
	if handoff != nil {
		builder.MultiNode = *handoff
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		return err
	}
	compose, err = resolveComposeTokenizerTraining(context, compose, cache, stderr)
	if err != nil {
		return err
	}
	compose, err = builder.ResolveCompose(context.Execution, name, compose, true)
	if err != nil {
		return err
	}
	requestedCompose := compose
	for _, stage := range compose.Stages {
		if err := validateDistributedBatchSize("stage "+stage.Name, stage.Parameters.BatchSize, stage.Parameters.GradientAccumulation, cluster.WorldSize); err != nil {
			return err
		}
	}
	if err := builder.CheckComposeTarget(name, compose); err != nil {
		return err
	}
	pending, err := model.HasPendingCompose(builder.Root, name)
	if err != nil {
		return err
	}
	var skipped []model.SkippedCorpus
	var inspection model.Inspection
	if exists, err := model.Exists(builder.Root, name); err != nil {
		return err
	} else if exists {
		inspection, err = model.Inspect(builder.Root, name)
		if err != nil {
			return err
		}
		if pending {
			compose, skipped, err = model.NormalizePendingComposeRequest(builder.Root, name, compose)
			if err != nil {
				return err
			}
		} else {
			compose, skipped = model.SkipCompletedCorpora(compose, inspection)
		}
		for _, corpus := range skipped {
			fmt.Fprintf(stderr, "preflight/%s          skipped %s (already completed by this model)\n", corpus.Stage, corpus.Path)
		}
		if len(compose.Stages) == 0 && completesWithoutCompose(pending, compose) {
			_, err := finishCompletedComposeNoop(context, name, composePath, requestedCompose, inspection, skipped, stdout, io.Discard)
			return err
		}
	}
	builder.ComposeName = filepath.Base(composePath)
	corpusTargets, err := sanityCheckComposeCorpora(context.Execution, compose, stderr)
	if err != nil {
		return err
	}
	objectives := make([]string, 0, len(compose.Stages))
	for _, stage := range compose.Stages {
		if !slices.Contains(objectives, stage.Objective) {
			objectives = append(objectives, stage.Objective)
		}
	}
	// A merge-only compose trains nothing, so it needs no training backend.
	if len(objectives) > 0 {
		if err := builder.CheckBackend(context.Execution, compose.Architecture, objectives); err != nil {
			return err
		}
	}
	builder.PreparedCacheDirectory = filepath.Join(cache.Scratch(), "prepared")
	builder.PreparedCacheMaxBytes = cache.MaxBytes()
	prepared := make([]model.PreparedStage, 0, len(compose.Stages))
	for _, stage := range compose.Stages {
		resolved, err := planModelStage(context, stage, corpusTargets[stage.Name], cache, stderr)
		if err != nil {
			return err
		}
		prepared = append(prepared, resolved)
	}
	builder.StagePreparer = func(execution stdcontext.Context, planned model.PreparedStage) (model.PreparedStage, error) {
		stageContext := context
		stageContext.Execution = execution
		return materializeModelStage(stageContext, planned.Stage, planned.BOM, cache, stderr, boolOption(context, "audit"))
	}
	builder.StageReleaser = func(model.PreparedStage) error {
		_, err := cache.PurgeUsed()
		return err
	}
	result, err := builder.Compose(context.Execution, name, compose, prepared)
	if err != nil {
		return err
	}
	if _, err := cache.PurgeUsed(); err != nil {
		return fmt.Errorf("purge successful compose scratch: %w", err)
	}
	if context.JSON {
		return writeJSON(stdout, struct {
			Compose string           `json:"compose"`
			Result  model.Inspection `json:"result"`
		}{Compose: composePath, Result: result})
	}
	return writeModelMutationResult(context, stdout, result, "trained")
}

func validateDistributedBatchSize(label string, batchSize, accumulation int64, worldSize int) error {
	if worldSize <= 1 {
		return nil
	}
	if accumulation == 0 {
		accumulation = 1
	}
	if accumulation < 1 || batchSize%accumulation != 0 {
		return fmt.Errorf("%s gradient accumulation %d must divide global batch size %d", label, accumulation, batchSize)
	}
	microBatch := batchSize / accumulation
	if microBatch < int64(worldSize) || microBatch%int64(worldSize) != 0 {
		return fmt.Errorf("%s global micro-batch size %d must be at least and divisible by distributed world size %d", label, microBatch, worldSize)
	}
	return nil
}

func sanityCheckComposeCorpora(execution stdcontext.Context, compose model.Compose, progress io.Writer) (map[string][]waldoindex.Target, error) {
	rootTargets, err := resolveIndexArgumentsWithWarningPolicy(execution, []string{""}, progress, true)
	if err != nil {
		return nil, fmt.Errorf("compose corpus sanity check: resolve selected index: %w", err)
	}
	configuredRoot := rootTargets[0].Root
	references := 0
	for _, stage := range compose.Stages {
		references += len(stage.Corpora)
	}
	fmt.Fprintf(progress, "preflight               checking %s corpus paths against index %s\n", humanInteger(int64(references)), configuredRoot)

	resolved := make(map[string][]waldoindex.Target, len(compose.Stages))
	refreshedRoots := map[string]bool{configuredRoot: true}
	var unavailable []string
	for _, stage := range compose.Stages {
		stageRoot := configuredRoot
		for index, selection := range stage.Corpora {
			var target waldoindex.Target
			if index == 0 {
				target, err = waldoindex.ResolveConfigured(configuredRoot, selection.Path)
			} else {
				target, err = waldoindex.Resolve(stageRoot, selection.Path)
			}
			if err != nil {
				unavailable = append(unavailable, fmt.Sprintf("  - stage %s: %s", stage.Name, selection.Path))
				continue
			}
			if index == 0 {
				if !refreshedRoots[target.Root] {
					if err := refreshIndexCheckout(execution, target.Root, progress); err != nil {
						return nil, fmt.Errorf("compose corpus sanity check: refresh index checkout %s: %w", target.Root, err)
					}
					refreshedRoots[target.Root] = true
					target, err = waldoindex.ResolveConfigured(configuredRoot, selection.Path)
					if err != nil {
						unavailable = append(unavailable, fmt.Sprintf("  - stage %s: %s", stage.Name, selection.Path))
						continue
					}
				}
				stageRoot = target.Root
			}
			resolved[stage.Name] = append(resolved[stage.Name], target)
		}
	}
	if len(unavailable) > 0 {
		return nil, fmt.Errorf("compose corpus sanity check failed before shard download\nselected index: %s\nunavailable corpus paths:\n%s\nrun `waldo index pull`; if the paths remain unavailable, publish the required index entries or correct the compose", configuredRoot, strings.Join(unavailable, "\n"))
	}
	fmt.Fprintf(progress, "preflight               passed; all %s corpus paths are available\n", humanInteger(int64(references)))
	return resolved, nil
}

func runModelContinue(context Context, args []string, stdout, stderr io.Writer) error {
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	name := args[0]
	inspection, err := model.Inspect(root, name)
	if err != nil {
		return err
	}
	pending, err := model.HasPendingCompose(root, name)
	if err != nil {
		return err
	}
	recoverableFailure := model.HasRecoverableCheckpointFailure(inspection)
	if !pending {
		state := "untrained"
		if len(inspection.Runs) > 0 {
			state = string(inspection.Runs[len(inspection.Runs)-1].State)
		}
		staleRunning := state == string(model.RunRunning)
		if !staleRunning && !recoverableFailure {
			return fmt.Errorf("model %q has no interrupted compose to continue (current state: %s)", name, state)
		}
		if staleRunning {
			fmt.Fprintf(stderr, "continue               checking abandoned running state for %s\n", name)
		} else {
			fmt.Fprintf(stderr, "continue               recovering checkpoint-backed failure for %s\n", name)
		}
	}
	if (pending || recoverableFailure) && len(inspection.RunBOMs) > 0 && inspection.RunBOMs[len(inspection.RunBOMs)-1].Execution.Nodes > 1 {
		return fmt.Errorf("model %q has an interrupted multi-host compose; continue runs single-host and would silently change the topology — re-run `waldo model train %s <compose>` with the original multi-host options (normally --hostfile)", name, name)
	}
	composePath, err := model.LatestComposePath(inspection.Path)
	if err != nil {
		return fmt.Errorf("locate last compose for model %q: %w", name, err)
	}
	if pending {
		compose, found, err := model.PendingCompose(root, name)
		if err != nil {
			return fmt.Errorf("load retained compose for model %q: %w", name, err)
		}
		if !found {
			return fmt.Errorf("model %q pending compose disappeared while preparing continuation", name)
		}
		file, err := os.CreateTemp("", "waldo-pending-compose-*.json")
		if err != nil {
			return fmt.Errorf("create retained compose input: %w", err)
		}
		composePath = file.Name()
		defer os.Remove(composePath)
		encoder := json.NewEncoder(file)
		encoder.SetIndent("", "  ")
		if err := encoder.Encode(compose); err != nil {
			_ = file.Close()
			return fmt.Errorf("write retained compose input: %w", err)
		}
		if err := file.Close(); err != nil {
			return fmt.Errorf("close retained compose input: %w", err)
		}
	}
	fmt.Fprintf(stderr, "continue               resuming %s from %s\n", name, composePath)
	return runModelComposeTraining(context, name, composePath, training.Cluster{}, stdout, stderr)
}

func runModelExport(context Context, args []string, stdout, stderr io.Writer) error {
	parsed, err := cobraModelExportOptions(context, args)
	if err != nil {
		return err
	}
	configuration, err := config.Load()
	if err != nil {
		return err
	}
	root, err := config.EffectiveModelRoot(configuration)
	if err != nil {
		return err
	}
	inspection, err := model.Inspect(root, parsed.Name)
	if err != nil {
		return err
	}
	if configuration.Disclosure.Provider == "" {
		return fmt.Errorf("model export requires provider information; run waldo config set disclosure.provider <provider.json>")
	}
	provider, err := disclosure.LoadProvider(configuration.Disclosure.Provider)
	if err != nil {
		return fmt.Errorf("load configured disclosure.provider: %w", err)
	}
	// The training behind the weights, through fine-tunes and merges, for both disclosures.
	history := model.TrainingHistory(root, inspection)
	report, err := disclosure.BuildEUGPAIReport(inspection, history, &provider, disclosure.ReleaseFromModel(inspection, history), time.Now())
	if err != nil {
		return err
	}
	if err := requireCompleteDisclosure(report, parsed.AllowIncomplete, stderr); err != nil {
		return err
	}
	euBOM, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	euBOM = append(euBOM, '\n')
	trainingBOMs := make([]corpus.BOM, 0, len(inspection.RunBOMs))
	attributed := map[string]bool{}
	for position, runBOM := range inspection.RunBOMs {
		if position < len(inspection.Runs) && inspection.Runs[position].State == model.RunComplete {
			trainingBOMs = append(trainingBOMs, runBOM.CorpusBOM)
			attributed[runBOM.CorpusBOMSHA256] = true
		}
	}
	// A fine-tune or merge also carries its ancestors' training data.
	for _, digest := range slices.Sorted(maps.Keys(history.Corpora)) {
		if used := history.Corpora[digest][0]; !attributed[digest] {
			if _, err := corpus.ReviewDistributable(used.BOM); err != nil {
				return fmt.Errorf("build training data attribution: ancestor %s run %s trained on a corpus that can't be redistributed: %w", used.Model, used.Run, err)
			}
			trainingBOMs = append(trainingBOMs, used.BOM)
		}
	}
	attribution, err := corpus.AttributionNotice(trainingBOMs)
	if err != nil {
		return fmt.Errorf("build training data attribution: %w", err)
	}
	signed := signing.Configured(configuration.Signing)
	finalize := func(string) error { return nil }
	if signed {
		finalize = func(directory string) error {
			return signing.SignExport(context.Execution, configuration.Signing, directory, stderr)
		}
	}
	var output string
	var quantization *modelexport.Quantization
	var preparedCalibration *calibration.Prepared
	var cache *lookaside.Cache
	if parsed.Quant != "" {
		resolved, err := modelquant.ResolveProfile(parsed.Quant)
		if err != nil {
			return err
		}
		runtime, err := modelquant.ResolveRuntime(context.Execution, parsed.Calibration != "")
		if err != nil {
			return err
		}
		quantization = &modelexport.Quantization{Requested: parsed.Quant, Resolved: resolved, Quantizer: runtime}
		if parsed.Calibration != "" {
			cache, err = lookaside.DefaultCache()
			if err != nil {
				return err
			}
			targets, err := resolveIndexArguments(context.Execution, []string{parsed.Calibration}, stderr)
			if err != nil {
				return fmt.Errorf("calibration: %w", err)
			}
			policy, err := corpus.NewLicensePolicy(nil, nil)
			if err != nil {
				return err
			}
			bom, err := corpus.BuildBOM(context.Execution, targets, policy, cache)
			if err != nil {
				return fmt.Errorf("calibration: %w", err)
			}
			fmt.Fprintf(stderr, "calibration        resolved %s: %s shards, %s reference tokens\n", strings.Join(bom.Paths, ", "), humanInteger(bom.Totals.Shards), humanCount(bom.Totals.Tokens))
			prepared, err := calibration.Prepare(context.Execution, bom, cache, calibration.DefaultTokens, calibration.DefaultSeed, func(event calibration.Progress) {
				if event.Current == 1 || event.Current%25 == 0 || event.Current == event.Total {
					fmt.Fprintf(stderr, "calibration        shard %s/%s  %s\n", humanInteger(int64(event.Current)), humanInteger(int64(event.Total)), event.Shard[:12])
				}
			})
			if err != nil {
				return err
			}
			preparedCalibration = &prepared
			defer prepared.Cleanup()
			quantization.Calibration = &modelexport.Calibration{TextPath: prepared.TextPath, Profile: prepared.BOM.Profile, ReferenceTokens: prepared.BOM.Corpus.Tokens, SampledTokens: prepared.BOM.SampledTokens, Records: prepared.BOM.Records, Shards: len(prepared.BOM.Shards), SelectionSHA256: prepared.BOM.SelectionSHA256, Seed: prepared.BOM.Seed, Evidence: json.RawMessage(prepared.JSON)}
			fmt.Fprintf(stderr, "calibration        selected %s byte tokens from %s records in %s shards\n", humanCount(prepared.BOM.SampledTokens), humanCount(prepared.BOM.Records), humanInteger(int64(len(prepared.BOM.Shards))))
		}
	}
	warnLineage := func(message string) { fmt.Fprintln(stderr, "warning: "+message) }
	var lineage []byte
	if parsed.Format != "waldo" {
		lineage, err = model.ReleaseLineage(root, inspection, warnLineage)
		if err != nil {
			return err
		}
	}
	switch parsed.Format {
	case "waldo":
		options := model.ExportOptions{Files: map[string][]byte{signing.EUBOM: euBOM, "ATTRIBUTION.md": attribution}, Warn: warnLineage}
		if signed {
			options.Finalize = finalize
		}
		output, err = model.ExportPackage(root, parsed.Name, parsed.Destination, options)
	case "huggingface":
		options := modelexport.Options{EUBOM: euBOM, Attribution: attribution, Lineage: lineage}
		if signed {
			options.Finalize = finalize
		}
		output, err = modelexport.ExportHuggingFace(context.Execution, inspection, parsed.Destination, options)
	case "mlx":
		options := modelexport.Options{EUBOM: euBOM, Attribution: attribution, Lineage: lineage}
		if signed {
			options.Finalize = finalize
		}
		output, err = modelexport.ExportMLX(context.Execution, inspection, parsed.Destination, options)
	case "gguf":
		options := modelexport.Options{EUBOM: euBOM, Attribution: attribution, Lineage: lineage, Quantization: quantization, Report: func(message string) { fmt.Fprintln(stderr, "quantization      "+message) }}
		if signed {
			options.Finalize = finalize
		}
		output, err = modelexport.ExportGGUF(context.Execution, inspection, parsed.Destination, options)
	case "ollama":
		options := modelexport.Options{EUBOM: euBOM, Attribution: attribution, Lineage: lineage, Quantization: quantization, Report: func(message string) { fmt.Fprintln(stderr, "quantization      "+message) }}
		if signed {
			options.Finalize = finalize
		}
		output, err = modelexport.ExportOllama(context.Execution, inspection, parsed.Destination, options)
	}
	if err != nil {
		return err
	}
	if preparedCalibration != nil {
		if _, err := cache.PurgeUsed(); err != nil {
			return fmt.Errorf("purge successful calibration scratch: %w", err)
		}
	}
	if !signed {
		fmt.Fprintln(stderr, "warning: model export is unsigned; configure signing.* to sign exports automatically")
	}
	if context.JSON {
		return writeJSON(stdout, struct {
			Name   string `json:"name"`
			Format string `json:"format"`
			Output string `json:"output"`
			Signed bool   `json:"signed"`
		}{parsed.Name, parsed.Format, output, signed})
	}
	fmt.Fprintf(stdout, "exported %s model %s to %s\n", parsed.Format, parsed.Name, output)
	return nil
}

type modelExportOptions struct {
	Name            string
	Destination     string
	Format          string
	Quant           string
	Calibration     string
	AllowIncomplete bool
}

func cobraModelExportOptions(context Context, args []string) (modelExportOptions, error) {
	result := modelExportOptions{
		Name: args[0], Destination: args[1],
		Format: stringOption(context, "format"), Quant: stringOption(context, "quant"),
		Calibration: stringOption(context, "calibration"), AllowIncomplete: boolOption(context, "allow-incomplete"),
	}
	if result.Format != "waldo" && result.Format != "huggingface" && result.Format != "mlx" && result.Format != "gguf" && result.Format != "ollama" {
		return modelExportOptions{}, fmt.Errorf("model export format %q is not implemented; use waldo, huggingface, mlx, gguf, or ollama", result.Format)
	}
	if result.Quant != "" && result.Format != "gguf" && result.Format != "ollama" {
		return modelExportOptions{}, fmt.Errorf("--quant is supported only with --format gguf or ollama")
	}
	if result.Quant != "" {
		if _, err := modelquant.ResolveProfile(result.Quant); err != nil {
			return modelExportOptions{}, err
		}
	}
	if result.Calibration != "" && result.Quant == "" {
		return modelExportOptions{}, fmt.Errorf("--calibration requires --quant")
	}
	return result, nil
}

func runModelRemove(context Context, args []string, stdout, _ io.Writer) error {
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	removed, err := model.Remove(root, args)
	if err != nil {
		return err
	}
	if context.JSON {
		return writeJSON(stdout, struct {
			Removed []string `json:"removed"`
		}{removed})
	}
	for _, name := range removed {
		fmt.Fprintf(stdout, "removed model %s\n", name)
	}
	return nil
}

var openModelChat = inference.Open
var openModelCheckpoint = inference.OpenCheckpoint
var modelChatInput io.Reader = os.Stdin
var modelChatTerminal = func() bool { return term.IsTerminal(int(os.Stdin.Fd())) }

func runModelChat(context Context, args []string, stdout, stderr io.Writer) error {
	name, prompt, options, runID, checkpointStep, raw, err := cobraModelChatOptions(context, args)
	if err != nil {
		return err
	}
	if configuration, err := config.Load(); err == nil && configuration.GPU.Throttle != nil && *configuration.GPU.Throttle == 0 {
		fmt.Fprintln(stderr, "warning: gpu.throttle is 0, so MLX chat waits until `waldo config set gpu.throttle` raises it")
	}
	root, err := configuredModelRoot()
	if err != nil {
		return err
	}
	inspection, err := model.Inspect(root, name)
	if err != nil {
		return err
	}
	if len(inspection.Model.Runs) == 0 && inspection.Origin == nil {
		return fmt.Errorf("model %q is untrained", name)
	}
	inspection, err = selectModelChatRun(inspection, runID, checkpointStep)
	if err != nil {
		return err
	}
	interaction := inspection.Model.Interaction
	if raw {
		interaction = model.Interaction{}
	}
	prompts := boolOption(context, "prompts")
	if prompts && (prompt != nil || !context.JSON) {
		return fmt.Errorf("--prompts reads its prompts from standard input and requires --json")
	}
	interactive := !prompts && prompt == nil && modelChatTerminal()
	if context.JSON && interactive {
		return fmt.Errorf("--json requires a positional prompt or piped standard input")
	}
	if !interactive && !prompts && prompt == nil {
		data, err := io.ReadAll(modelChatInput)
		if err != nil {
			return fmt.Errorf("read chat prompt from standard input: %w", err)
		}
		value := string(data)
		prompt = &value
	}
	if interactive {
		fmt.Fprintf(stderr, "loading model %s...\n", name)
	}
	var opened inference.Opened
	if checkpointStep > 0 {
		opened, err = openModelCheckpoint(context.Execution, inspection, runID, checkpointStep)
	} else {
		opened, err = openModelChat(context.Execution, inspection)
	}
	if err != nil {
		fmt.Fprintf(stderr, "warning: model chat unavailable: %v\n", err)
		return err
	}
	var chatErr error
	if interactive {
		chatErr = runInteractiveChat(context.Execution, opened, interaction, options, stdout)
	} else if prompts {
		chatErr = runPromptsChat(context, opened, interaction, options, stdout)
	} else {
		chatErr = runOneShotChat(context, opened, interaction, *prompt, options, stdout)
	}
	return errors.Join(chatErr, opened.Session.Close())
}

func cobraModelChatOptions(context Context, args []string) (string, *string, inference.Options, string, int64, bool, error) {
	options := inference.Options{MaxTokens: intOption(context, "max-tokens"), Temperature: float64Option(context, "temperature"), TopP: float64Option(context, "top-p")}
	if optionChanged(context, "seed") {
		seed := uint64Option(context, "seed")
		options.Seed = &seed
	}
	if err := options.Validate(); err != nil {
		return "", nil, options, "", 0, false, err
	}
	runID := strings.TrimSpace(stringOption(context, "run-id"))
	checkpointStep := int64Option(context, "checkpoint-step")
	if optionChanged(context, "checkpoint-step") && checkpointStep <= 0 {
		return "", nil, options, "", 0, false, fmt.Errorf("--checkpoint-step must be positive")
	}
	if checkpointStep > 0 && runID == "" {
		return "", nil, options, "", 0, false, fmt.Errorf("--checkpoint-step requires --run-id")
	}
	raw := boolOption(context, "raw")
	if len(args) == 2 {
		return args[0], &args[1], options, runID, checkpointStep, raw, nil
	}
	return args[0], nil, options, runID, checkpointStep, raw, nil
}

func selectModelChatRun(inspection model.Inspection, runID string, checkpointStep int64) (model.Inspection, error) {
	if runID == "" {
		return inspection, nil
	}
	for _, run := range inspection.BOM.Runs {
		if run.ID != runID {
			continue
		}
		if checkpointStep > 0 {
			if run.State != model.RunInterrupted || run.Simulated {
				return model.Inspection{}, fmt.Errorf("model %q run %q is not an interrupted real run", inspection.Model.Name, runID)
			}
			for position := range inspection.Runs {
				if inspection.Runs[position].ID != runID || inspection.Runs[position].Progress == nil {
					continue
				}
				for _, checkpoint := range inspection.Runs[position].Progress.Checkpoints {
					if checkpoint.Step == checkpointStep {
						return inspection, nil
					}
				}
			}
			return model.Inspection{}, fmt.Errorf("model %q run %q has no checkpoint at step %d", inspection.Model.Name, runID, checkpointStep)
		}
		if run.State != model.RunComplete || run.Simulated {
			return model.Inspection{}, fmt.Errorf("model %q run %q is not a complete real run", inspection.Model.Name, runID)
		}
		inspection.BOM.CurrentRunID = runID
		return inspection, nil
	}
	return model.Inspection{}, fmt.Errorf("model %q has no run %q", inspection.Model.Name, runID)
}

// runPromptsChat answers each input line, a JSON string, as runOneShotChat would with --json, so a
// caller with many prompts loads the model once; each result is one compact JSON line.
func runPromptsChat(context Context, opened inference.Opened, interaction model.Interaction, options inference.Options, stdout io.Writer) error {
	scanner := bufio.NewScanner(modelChatInput)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	number := 0
	for scanner.Scan() {
		number++
		if strings.TrimSpace(scanner.Text()) == "" {
			continue
		}
		var prompt *string
		if err := json.Unmarshal(scanner.Bytes(), &prompt); err != nil || prompt == nil {
			return fmt.Errorf("--prompts line %d is not a JSON string", number)
		}
		var result, line bytes.Buffer
		if err := runOneShotChat(context, opened, interaction, *prompt, options, &result); err != nil {
			return fmt.Errorf("--prompts line %d: %w", number, err)
		}
		if err := json.Compact(&line, result.Bytes()); err != nil {
			return err
		}
		line.WriteByte('\n')
		if _, err := stdout.Write(line.Bytes()); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("--prompts line %d: %w", number+1, err)
	}
	return nil
}

func runOneShotChat(context Context, opened inference.Opened, interaction model.Interaction, prompt string, options inference.Options, stdout io.Writer) error {
	renderedPrompt := interaction.Prompt("", prompt)
	options.Stop = interaction.Stops()
	markdownOutput := newLiveMarkdownOutput(stdout)
	renderer := safeTokenWriter{writer: markdownOutput}
	stopper := stoppingTokenWriter{stops: options.Stop, write: renderer.Write}
	result, err := opened.Session.Generate(context.Execution, renderedPrompt, options, func(token inference.Token) error {
		if context.JSON {
			return nil
		}
		return stopper.Write(token.Bytes)
	})
	if err != nil {
		return err
	}
	if context.JSON {
		result.Text = interaction.TrimResponse(result.Text)
		rendered := ""
		if interaction.Conversational() {
			rendered = renderedPrompt
		}
		return writeJSON(stdout, struct {
			Model                 string           `json:"model"`
			SourceType            string           `json:"source_type"`
			SourceID              string           `json:"source_id"`
			RunID                 string           `json:"run_id,omitempty"`
			CheckpointStep        int64            `json:"checkpoint_step,omitempty"`
			InterruptedCheckpoint bool             `json:"interrupted_checkpoint,omitempty"`
			Prompt                string           `json:"prompt"`
			RenderedPrompt        string           `json:"rendered_prompt,omitempty"`
			Result                inference.Result `json:"result"`
		}{
			Model: opened.Description.Model, SourceType: opened.Description.SourceType, SourceID: opened.Description.SourceID,
			RunID: opened.Description.RunID, CheckpointStep: opened.Description.CheckpointStep, InterruptedCheckpoint: opened.Description.InterruptedCheckpoint,
			Prompt: prompt, RenderedPrompt: rendered, Result: result,
		})
	}
	if err := stopper.Flush(); err != nil {
		return err
	}
	if err := renderer.Flush(); err != nil {
		return err
	}
	return markdownOutput.Finish()
}

func runInteractiveChat(ctx stdcontext.Context, opened inference.Opened, interaction model.Interaction, options inference.Options, stdout io.Writer) error {
	fmt.Fprintf(stdout, "OpenWALDO model %s\n", opened.Description.Model)
	fmt.Fprintf(stdout, "Backend: %s\n", strings.ToUpper(opened.Description.Backend))
	fmt.Fprintf(stdout, "Context: %d tokens\n", opened.Description.ContextTokens)
	if opened.Description.InterruptedCheckpoint {
		fmt.Fprintf(stdout, "Checkpoint: interrupted run %s at exact step %d (model lifecycle unchanged)\n", opened.Description.RunID, opened.Description.CheckpointStep)
	}
	if interaction.Conversational() {
		fmt.Fprintf(stdout, "Mode: user/assistant conversation (%s)\n", interaction.Template)
		options.Stop = interaction.Stops()
	} else {
		fmt.Fprintln(stdout, "Mode: raw causal continuation (this model has no chat template)")
	}
	fmt.Fprintln(stdout, "Commands: /clear, /help, /exit")
	reader := bufio.NewReader(modelChatInput)
	history := ""
	for {
		fmt.Fprint(stdout, "\nyou> ")
		line, err := reader.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		line = strings.TrimRight(line, "\r\n")
		if line == "" && errors.Is(err, io.EOF) {
			fmt.Fprintln(stdout)
			return nil
		}
		switch line {
		case "/exit":
			return nil
		case "/clear":
			history = ""
			fmt.Fprintln(stdout, "context cleared")
			continue
		case "/help":
			fmt.Fprintln(stdout, "/clear resets context; /exit or Ctrl-D closes the session")
			continue
		}
		prompt := interaction.Prompt(history, line)
		fmt.Fprintf(stdout, "%s>\n", opened.Description.Model)
		markdownOutput := newLiveMarkdownOutput(stdout)
		renderer := safeTokenWriter{writer: markdownOutput}
		stopper := stoppingTokenWriter{stops: options.Stop, write: renderer.Write}
		result, generateErr := opened.Session.Generate(ctx, prompt, options, func(token inference.Token) error {
			return stopper.Write(token.Bytes)
		})
		if generateErr != nil {
			return generateErr
		}
		if err := stopper.Flush(); err != nil {
			return err
		}
		if err := renderer.Flush(); err != nil {
			return err
		}
		response := interaction.TrimResponse(result.Text)
		if err := markdownOutput.Finish(); err != nil {
			return err
		}
		history = boundChatHistory(interaction.CompleteTurn(prompt, response), opened.Description.ContextTokens, opened.Codec)
		if errors.Is(err, io.EOF) {
			return nil
		}
	}
}

type stoppingTokenWriter struct {
	stops   []string
	pending []byte
	write   func([]byte) error
	stopped bool
}

func (writer *stoppingTokenWriter) Write(value []byte) error {
	if writer.stopped || len(value) == 0 {
		return nil
	}
	writer.pending = append(writer.pending, value...)
	stopAt := -1
	maxStop := 0
	for _, stop := range writer.stops {
		maxStop = max(maxStop, len(stop))
		if index := bytes.Index(writer.pending, []byte(stop)); index >= 0 && (stopAt < 0 || index < stopAt) {
			stopAt = index
		}
	}
	if stopAt >= 0 {
		if stopAt > 0 && writer.write != nil {
			if err := writer.write(writer.pending[:stopAt]); err != nil {
				return err
			}
		}
		writer.pending = nil
		writer.stopped = true
		return nil
	}
	keep := maxStop - 1
	if keep < 0 {
		keep = 0
	}
	if emit := len(writer.pending) - keep; emit > 0 {
		if writer.write != nil {
			if err := writer.write(writer.pending[:emit]); err != nil {
				return err
			}
		}
		writer.pending = append(writer.pending[:0], writer.pending[emit:]...)
	}
	return nil
}

func (writer *stoppingTokenWriter) Flush() error {
	if !writer.stopped && len(writer.pending) > 0 && writer.write != nil {
		if err := writer.write(writer.pending); err != nil {
			return err
		}
	}
	writer.pending = nil
	return nil
}

func boundChatHistory(history string, contextTokens int, codec training.TokenCodec) string {
	if contextTokens < 1 || len(history) <= contextTokens {
		return history
	}
	if codec == nil {
		return trimPartialRune(history[len(history)-contextTokens:])
	}
	ids := codec.Encode(history)
	if len(ids) <= contextTokens {
		return history
	}
	// A suffix can start inside a UTF-8 character or tokenize differently
	// without its prefix. Back off by 1, 2, 4, ... tokens if it expands.
	for drop := 0; drop < contextTokens; drop = 2*drop + 1 {
		suffix := trimPartialRune(codec.Decode(ids[len(ids)-contextTokens+drop:]))
		if len(suffix) <= contextTokens || codec.Count(suffix) <= contextTokens {
			return suffix
		}
	}
	return trimPartialRune(history[len(history)-contextTokens:])
}

func trimPartialRune(text string) string {
	for len(text) > 0 && !utf8.RuneStart(text[0]) {
		text = text[1:]
	}
	return text
}

func configuredModelRoot() (string, error) {
	configuration, err := config.Load()
	if err != nil {
		return "", err
	}
	return config.EffectiveModelRoot(configuration)
}

func configuredModelBuilderForCluster(commandContext Context, progress io.Writer, cluster training.Cluster) (model.Builder, error) {
	configuration, err := config.Load()
	if err != nil {
		return model.Builder{}, err
	}
	root, err := config.EffectiveModelRoot(configuration)
	if err != nil {
		return model.Builder{}, err
	}
	type terminalWriter interface{ Fd() uintptr }
	progressTerminal := false
	if writer, ok := progress.(terminalWriter); ok {
		progressTerminal = term.IsTerminal(int(writer.Fd()))
	}
	barActive := false
	builder := model.Builder{Root: root, Progress: func(event model.Progress) {
		if commandContext.JSON {
			_ = json.NewEncoder(progress).Encode(event)
		} else {
			if event.Bar != nil && progressTerminal {
				fmt.Fprintf(progress, "\r\x1b[K%s", formatModelProgressBar(*event.Bar))
				barActive = !event.Bar.Complete
				if event.Bar.Complete {
					fmt.Fprintln(progress)
				}
				if commandContext.Progress != nil {
					commandContext.Progress(event)
				}
				return
			}
			if barActive {
				fmt.Fprintln(progress)
				barActive = false
			}
			label := event.Phase
			if event.Stage != "" {
				label += "/" + event.Stage
			}
			message := modelProgressMessage(event)
			if event.State != "" {
				fmt.Fprintf(progress, "%-22s %-11s %s\n", label, event.State, message)
			} else {
				fmt.Fprintf(progress, "%-22s %s\n", label, message)
			}
		}
		if commandContext.Progress != nil {
			commandContext.Progress(event)
		}
	}}
	builder.OriginPuller = &model.Puller{Client: &http.Client{}, Progress: func(event model.PullProgress) {
		fmt.Fprintln(progress, event.Message)
	}}
	backend := config.EffectiveModelBackend(configuration)
	resolver := training.NewEnvironmentResolverForCluster(backend, cluster)
	builder.Resolver = training.ResolverFunc(func(execution stdcontext.Context, request training.ResolveRequest) (training.Selection, error) {
		selection, err := resolver.Resolve(execution, request)
		if err != nil {
			if commandContext.JSON {
				_ = json.NewEncoder(progress).Encode(model.Progress{Phase: "backend", State: "unavailable", Message: err.Error()})
			}
		}
		return selection, err
	})
	if cluster.Nodes > 1 && cluster.NodeRank == 0 {
		builder.MultiNode = model.MultiNodeHandoff{RendezvousID: cluster.RendezvousID, Nodes: cluster.Nodes, StageOrdinal: 1, StageCount: 1}
	}
	return builder, nil
}

func formatModelProgressBar(bar model.ProgressBar) string {
	const width = 24
	filled := 0
	if bar.Total > 0 {
		filled = int(float64(bar.Current) * width / float64(bar.Total))
		if filled > width {
			filled = width
		}
	}
	return fmt.Sprintf("  %-8s [%-24s] %3d%%  %s/%s sequences  %s",
		bar.Label, strings.Repeat("=", filled), percentage(bar.Current, bar.Total),
		humanInteger(bar.Current), humanInteger(bar.Total), bar.Detail)
}

func configuredModelBuilder(commandContext Context, progress io.Writer) (model.Builder, error) {
	return configuredModelBuilderForCluster(commandContext, progress, training.Cluster{})
}

func modelProgressMessage(event model.Progress) string {
	if event.Training == nil || event.Training.Kind != "progress" || event.Training.Step <= 1 || event.Training.ETASeconds <= 0 {
		return event.Message
	}
	return fmt.Sprintf("%s, ETA %s", event.Message, compactDuration(event.Training.ETASeconds))
}

func compactDuration(seconds int64) string {
	days := seconds / (24 * 60 * 60)
	seconds %= 24 * 60 * 60
	hours := seconds / (60 * 60)
	seconds %= 60 * 60
	minutes := seconds / 60
	seconds %= 60
	switch {
	case days > 0:
		return fmt.Sprintf("%dd %dh", days, hours)
	case hours > 0:
		return fmt.Sprintf("%dh %dm", hours, minutes)
	case minutes > 0:
		return fmt.Sprintf("%dm %ds", minutes, seconds)
	default:
		return fmt.Sprintf("%ds", seconds)
	}
}

// An older automatic plan omitted one target per record per epoch. If that
// changed the schedule, retrying the same command would start a new run.
func checkAutomaticRetry(inspection model.Inspection, prepared model.PreparedStage) error {
	n := len(inspection.RunBOMs)
	if n == 0 {
		return nil
	}
	last, prior := inspection.Runs[n-1], inspection.RunBOMs[n-1]
	if last.State != model.RunInterrupted || last.Progress == nil || len(last.Progress.Checkpoints) == 0 ||
		prior.Stage != prepared.Stage.Name || prior.StageType != prepared.Stage.Type || prior.Objective != prepared.Stage.Objective {
		return nil
	}
	old, next := prior.Parameters, prepared.Stage.Parameters
	if old.Steps >= next.Steps || old.Epochs != next.Epochs || old.BatchSize != next.BatchSize || old.SequenceLength != next.SequenceLength ||
		old.LearningRate != next.LearningRate || old.Seed != next.Seed {
		return nil
	}
	// Compare the persisted representation, which can omit empty slices.
	previous, err := json.Marshal(prior.CorpusBOM)
	if err != nil {
		return err
	}
	current, err := json.Marshal(prepared.BOM)
	if err != nil || !bytes.Equal(previous, current) {
		return err
	}
	return fmt.Errorf("interrupted run %s used %d steps, but continuous byte packing now requires %d; resume with the original WALDO binary", prior.ID, old.Steps, next.Steps)
}

func prepareDefaultTrainingStage(context Context, inspection model.Inspection, paths []string, epochs int64, batch int64, learningRate float64, seed uint64, audit bool, cache *lookaside.Cache, progress io.Writer) (model.PreparedStage, error) {
	architecture := inspection.Model.Architecture
	if architecture.Tokenizer.Name != "byte" || architecture.Tokenizer.Revision != training.ByteTokenizerRevision || architecture.VocabularySize != 259 {
		return model.PreparedStage{}, fmt.Errorf("automatic one-pass training currently requires byte@%s with vocabulary_size 259; subword models train from a compose file", training.ByteTokenizerRevision)
	}
	targets, err := resolveIndexArgumentsWithWarning(context.Execution, paths, progress)
	if err != nil {
		return model.PreparedStage{}, err
	}
	policy, err := corpus.NewLicensePolicy(nil, nil)
	if err != nil {
		return model.PreparedStage{}, err
	}
	bom, err := corpus.BuildBOM(context.Execution, targets, policy, cache)
	if err != nil {
		return model.PreparedStage{}, err
	}
	sequence := int64(inspection.Model.Architecture.ContextTokens)
	stageName := fmt.Sprintf("train-%04d", len(inspection.Model.Runs)+1)
	if len(inspection.Model.Runs) > 0 {
		last := inspection.Model.Runs[len(inspection.Model.Runs)-1]
		if last.State == model.RunInterrupted && strings.HasPrefix(last.Stage, "train-") {
			stageName = last.Stage
		}
	}
	stage := model.Stage{
		Name: stageName, Type: "pre-training",
		Objective: "causal-language-modeling", Corpora: model.NewCorpusSelections(paths),
		Parameters: training.Parameters{Epochs: epochs, Steps: 1, BatchSize: batch, SequenceLength: sequence, LearningRate: learningRate, Seed: seed},
	}
	prepared, err := materializeModelStage(context, stage, bom, cache, progress, audit)
	if err != nil {
		return model.PreparedStage{}, err
	}
	resolved, err := prepared.Stage.ResolveParameters()
	if err != nil {
		return model.PreparedStage{}, err
	}
	partition, err := training.NewRecordPartitionContext(context.Execution, prepared.Inputs, resolved, nil)
	if err != nil {
		return model.PreparedStage{}, err
	}
	tokenTargets, err := partition.TrainingByteTargets(context.Execution)
	if err != nil {
		return model.PreparedStage{}, err
	}
	capacity := batch * sequence
	steps := tokenTargets / capacity
	if tokenTargets%capacity != 0 {
		steps++
	}
	prepared.Stage.Parameters.Steps = steps
	if err := checkAutomaticRetry(inspection, prepared); err != nil {
		return model.PreparedStage{}, err
	}
	epochLabel := "epochs"
	if epochs == 1 {
		epochLabel = "epoch"
	}
	fmt.Fprintf(progress, "preflight/%s          training %s %s, %s byte targets, %s optimizer steps (%s × %s tokens); held out %s records\n", stage.Name, humanInteger(epochs), epochLabel, humanCount(tokenTargets), humanInteger(steps), humanInteger(batch), humanInteger(sequence), humanInteger(partition.Evaluation.Records))
	return model.PrepareStage(prepared.Stage, prepared.BOM, prepared.Inputs)
}

func prepareModelStage(context Context, stage model.Stage, targets []waldoindex.Target, cache *lookaside.Cache, progress io.Writer, audit bool) (model.PreparedStage, error) {
	planned, err := planModelStage(context, stage, targets, cache, progress)
	if err != nil {
		return model.PreparedStage{}, err
	}
	return materializeModelStage(context, planned.Stage, planned.BOM, cache, progress, audit)
}

func planModelStage(context Context, stage model.Stage, targets []waldoindex.Target, cache *lookaside.Cache, progress io.Writer) (model.PreparedStage, error) {
	policy, err := corpus.NewLicensePolicy(nil, nil)
	if err != nil {
		return model.PreparedStage{}, err
	}
	bom, err := corpus.BuildBOM(context.Execution, targets, policy, cache)
	if err != nil {
		return model.PreparedStage{}, fmt.Errorf("stage %s: %w", stage.Name, err)
	}
	recordFilter, err := stage.RecordFilterPolicy(bom.Paths)
	if err != nil {
		return model.PreparedStage{}, fmt.Errorf("stage %s: %w", stage.Name, err)
	}
	parameters, err := stage.ResolvePlanningParameters()
	if err != nil {
		return model.PreparedStage{}, fmt.Errorf("stage %s training profile: %w", stage.Name, err)
	}
	if parameters.DistributionPolicy == corpus.DistributionPolicyDistributable {
		if recordFilter == nil {
			recordFilter = &corpus.RecordFilterPolicy{Schema: corpus.RecordFilterSchema}
		}
		recordFilter.Distributable = true
	}
	bom.RecordFilter = recordFilter
	if err := bom.Validate(); err != nil {
		return model.PreparedStage{}, fmt.Errorf("stage %s filtered corpus BOM: %w", stage.Name, err)
	}
	if err := reviewPlannedStageDistribution(stage, bom); err != nil {
		return model.PreparedStage{}, err
	}
	emitUnassessedFilterWarning(progress, stage.Name, bom)
	return model.PlanStage(stage, bom)
}

func reviewPlannedStageDistribution(stage model.Stage, bom corpus.BOM) error {
	parameters, err := stage.ResolvePlanningParameters()
	if err != nil {
		return fmt.Errorf("stage %s training profile: %w", stage.Name, err)
	}
	if parameters.DistributionPolicy != corpus.DistributionPolicyDistributable {
		return nil
	}
	if _, err := corpus.ReviewDistributable(bom); err != nil {
		return fmt.Errorf("stage %s distributable corpus gate: %w", stage.Name, err)
	}
	return nil
}

func emitUnassessedFilterWarning(output io.Writer, stageName string, bom corpus.BOM) {
	if bom.RecordFilter == nil {
		return
	}
	fields := map[string]bool{}
	affected := 0
	for _, selected := range bom.Shards {
		if selected.RecordKind == record.KindConversation || selected.RecordSchema >= shard.TextRecordSchema {
			continue
		}
		corpusPath := selectedCorpusGroup(selected.Manifest, bom.Paths)
		shardFields := bom.RecordFilter.ContentAssessmentExclusions(corpusPath)
		if len(shardFields) == 0 {
			continue
		}
		affected++
		for _, field := range shardFields {
			fields[field] = true
		}
	}
	if affected == 0 {
		return
	}
	names := make([]string, 0, len(fields))
	for field := range fields {
		names = append(names, field)
	}
	slices.Sort(names)
	shardLabel, reference := "shards", "those shards"
	if affected == 1 {
		shardLabel, reference = "shard", "that shard"
	}
	fmt.Fprintf(output, "warning: stage %s: %s schema-1 %s have no content assessments; %s filters will be ignored for records from %s\n", stageName, humanInteger(int64(affected)), shardLabel, strings.Join(names, ", "), reference)
}

func materializeModelStage(context Context, stage model.Stage, bom corpus.BOM, cache *lookaside.Cache, progress io.Writer, audit bool) (model.PreparedStage, error) {
	if stage.Parameters.Epochs > 0 {
		fmt.Fprintf(progress, "preflight/%s          epoch-based training requires every selected shard to be materialized (or reused from cache) and hash-verified so WALDO can apply filters, tokenize each complete corpus pass, and determine the exact optimizer-step count before GPU training\n", stage.Name)
	}
	fmt.Fprintf(progress, "preflight/%s          resolving %s shards, %s records, %s reference tokens\n", stage.Name, humanInteger(bom.Totals.Shards), humanCount(bom.Totals.Docs), humanCount(bom.Totals.Tokens))
	materialized, err := corpus.Materialize(context.Execution, bom, cache, modelMaterializeProgressPrinter(progress))
	if err != nil {
		return model.PreparedStage{}, err
	}
	inputs := verifiedTrainingInputs(materialized, bom)
	paths := make([]string, 0, len(inputs))
	for _, input := range inputs {
		paths = append(paths, input.Path)
	}
	if audit {
		fmt.Fprintf(progress, "preflight/%s          auditing %s materialized shards\n", stage.Name, humanInteger(int64(len(paths))))
		audited, err := shard.VerifyWithOptions(context.Execution, paths, shard.AuditOptions{Progress: auditProgressPrinter(progress)})
		if err != nil {
			return model.PreparedStage{}, fmt.Errorf("stage %s shard audit: %w", stage.Name, err)
		}
		if audited.Records != bom.Totals.Docs || audited.Tokens != bom.Totals.Tokens || audited.EncodedBytes != bom.Totals.Bytes {
			return model.PreparedStage{}, fmt.Errorf("stage %s audited totals differ from index manifests", stage.Name)
		}
		if err := corpus.AttachShardAttestations(&bom, materialized.Objects); err != nil {
			return model.PreparedStage{}, fmt.Errorf("stage %s shard BOM evidence: %w", stage.Name, err)
		}
	}
	return model.PrepareStage(stage, bom, inputs)
}

func verifiedTrainingInputs(materialized corpus.Materialized, bom corpus.BOM) []training.Input {
	seen := map[string]bool{}
	var inputs []training.Input
	for _, object := range materialized.Objects {
		if seen[object.Shard.SHA256] {
			continue
		}
		seen[object.Shard.SHA256] = true
		inputs = append(inputs, training.Input{Path: object.Path, SHA256: object.Shard.SHA256, Bytes: object.Shard.Bytes, Records: object.Shard.Docs, Corpus: selectedCorpusGroup(object.Shard.Manifest, bom.Paths), RecordFilter: bom.RecordFilter})
	}
	return inputs
}

func selectedCorpusGroup(manifest string, selections []string) string {
	best := ""
	bestLogicalLength := 0
	manifestLogical := strings.TrimSuffix(strings.TrimSuffix(strings.TrimSpace(manifest), ".yaml"), ".json")
	for _, selection := range selections {
		selection = strings.TrimSuffix(strings.TrimSpace(selection), "/")
		logical := strings.TrimSuffix(strings.TrimSuffix(selection, ".yaml"), ".json")
		if manifestLogical == logical || strings.HasPrefix(manifestLogical, logical+"/") {
			if len(logical) > bestLogicalLength {
				best = selection
				bestLogicalLength = len(logical)
			}
		}
	}
	return best
}

func modelMaterializeProgressPrinter(output io.Writer) func(corpus.MaterializeProgress) {
	type terminalWriter interface{ Fd() uintptr }
	terminal := false
	if writer, ok := output.(terminalWriter); ok {
		terminal = term.IsTerminal(int(writer.Fd()))
	}
	lastUpdate := time.Time{}
	return func(event corpus.MaterializeProgress) {
		if !terminal {
			if event.Phase == "complete" {
				fmt.Fprintln(output, formatMaterializeProgress(event))
			}
			return
		}
		now := time.Now()
		if event.Phase != "complete" && !lastUpdate.IsZero() && now.Sub(lastUpdate) < 100*time.Millisecond {
			return
		}
		lastUpdate = now
		fmt.Fprintf(output, "\r\x1b[K%s", formatMaterializeProgress(event))
		if event.Phase == "complete" && event.Current == event.Total {
			fmt.Fprintln(output)
		}
	}
}

func formatMaterializeProgress(event corpus.MaterializeProgress) string {
	const width = 24
	filled := 0
	if event.TotalBytes > 0 {
		filled = int(event.Bytes * width / event.TotalBytes)
		if filled > width {
			filled = width
		}
	}
	phase := event.Phase
	if phase == "complete" {
		phase = "verified"
	}
	return fmt.Sprintf("  materialize [%-24s] %3d%%  %s/%s  %s/%s  %-8s %s",
		strings.Repeat("=", filled), percentage(event.Bytes, event.TotalBytes),
		humanInteger(int64(event.Current)), humanInteger(int64(event.Total)),
		humanBytes(event.Bytes), humanBytes(event.TotalBytes), phase, event.Shard.SHA256[:12])
}

func percentage(current, total int64) int64 {
	if total <= 0 {
		return 0
	}
	value := current * 100 / total
	if value > 100 {
		return 100
	}
	return value
}

func writeModelMutationResult(context Context, stdout io.Writer, inspection model.Inspection, verb string) error {
	if context.JSON {
		return writeJSON(stdout, inspection)
	}
	fmt.Fprintf(stdout, "%s model %s\n", verb, inspection.Model.Name)
	fmt.Fprintf(stdout, "  location      %s\n", inspection.Path)
	fmt.Fprintf(stdout, "  model id      %s\n", shortModelHash(inspection.Model.ID))
	fmt.Fprintf(stdout, "  runs          %s\n", humanInteger(int64(len(inspection.Model.Runs))))
	if len(inspection.RunBOMs) > 0 {
		backend := inspection.RunBOMs[len(inspection.RunBOMs)-1].Execution.Backend
		fmt.Fprintf(stdout, "  backend       %s@%s\n", backend.Name, backend.Revision)
		if backend.Name == "fake" {
			fmt.Fprintln(stdout, "  warning       explicitly simulated; artifacts are not trained model weights")
		}
	}
	return nil
}

func shortModelHash(value string) string {
	if len(value) > 12 {
		return value[:12]
	}
	return value
}

func humanIntegerUint(value uint64) string {
	if value <= uint64(^uint64(0)>>1) {
		return humanInteger(int64(value))
	}
	return fmt.Sprintf("%d", value)
}

func humanModelParameters(value uint64) string {
	exact := humanIntegerUint(value)
	if value > uint64(math.MaxInt64) {
		return exact
	}
	compact := humanCount(int64(value))
	if compact == exact {
		return exact
	}
	return fmt.Sprintf("%s (%s)", compact, exact)
}

func humanBytesUint(value uint64) string {
	if value <= uint64(^uint64(0)>>1) {
		return humanBytes(int64(value))
	}
	return fmt.Sprintf("%d B", value)
}

func originMerge(inspection model.Inspection) *model.MergeRecord {
	merge, _ := model.ReadMerge(inspection)
	return merge
}
