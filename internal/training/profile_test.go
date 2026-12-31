// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/parquet-go/parquet-go"
)

func TestResolveParametersPinsVersionedDefaultsAndOverrides(t *testing.T) {
	parameters := Parameters{Steps: 1000, BatchSize: 8, SequenceLength: 512, LearningRate: 0.0003, Seed: 42}
	resolved, err := ResolveParameters(parameters)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Profile != DefaultProfile || resolved.ProfileSchema != 1 || resolved.Epochs != 1 || resolved.Optimizer.Name != "adamw" || resolved.Optimizer.WeightDecay != 0.1 || resolved.Schedule.Name != "cosine" || resolved.Schedule.WarmupSteps != 100 || resolved.Data.Order != "bounded-shuffle-v1" || resolved.Data.Packing != "continuous-eos-v1" || resolved.Evaluation == nil || resolved.Evaluation.Selection != "indexed-sample-v1" || resolved.Evaluation.Fraction != 0.01 || resolved.Evaluation.MaxRecords != 256 || resolved.Evaluation.MaxBytes != 1024*1024 || resolved.CheckpointEvery != 500 || resolved.EvaluateEvery != 500 || resolved.PlannedTokenCapacity != 4_096_000 {
		t.Fatalf("resolved = %+v", resolved)
	}
	encoded, err := json.Marshal(resolved)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(encoded, []byte(`"epochs":1`)) {
		t.Fatalf("resolved parameters do not persist the default epoch: %s", encoded)
	}
	zeroFloat := 0.0
	zeroInt := int64(0)
	buffer := 7
	bufferBytes := int64(4096)
	parameters.WeightDecay = &zeroFloat
	parameters.WarmupSteps = &zeroInt
	parameters.CheckpointEvery = &zeroInt
	parameters.EvaluateEvery = &zeroInt
	parameters.ShuffleBufferRecords = &buffer
	parameters.ShuffleBufferBytes = &bufferBytes
	resolved, err = ResolveParameters(parameters)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Optimizer.WeightDecay != 0 || resolved.Schedule.WarmupSteps != 0 || resolved.CheckpointEvery != 0 || resolved.EvaluateEvery != 0 || resolved.Data.ShuffleBufferRecords != 7 || resolved.Data.ShuffleBufferBytes != 4096 {
		t.Fatalf("overrides = %+v", resolved)
	}
	bad := parameters
	bad.Profile = "unknown"
	if _, err := ResolveParameters(bad); err == nil {
		t.Fatal("unknown profile accepted")
	}
	bad = parameters
	bad.Epochs = -1
	if _, err := ResolveParameters(bad); err == nil {
		t.Fatal("negative epochs accepted")
	}
}

func TestResolveParametersCheckpointRetention(t *testing.T) {
	base := Parameters{Steps: 1000, BatchSize: 8, SequenceLength: 512, LearningRate: 0.0003, Seed: 42}
	resolved, err := ResolveParameters(base)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.KeepLastCheckpoints != 0 {
		t.Fatalf("default keep_last_checkpoints = %d", resolved.KeepLastCheckpoints)
	}
	encoded, err := json.Marshal(resolved)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(encoded, []byte("keep_last_checkpoints")) {
		t.Fatalf("default resolved parameters persist keep_last_checkpoints: %s", encoded)
	}
	keep := int64(3)
	base.KeepLastCheckpoints = &keep
	resolved, err = ResolveParameters(base)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.KeepLastCheckpoints != 3 {
		t.Fatalf("keep_last_checkpoints = %d", resolved.KeepLastCheckpoints)
	}
	negative := int64(-1)
	base.KeepLastCheckpoints = &negative
	if _, err := ResolveParameters(base); err == nil || err.Error() != "keep_last_checkpoints must be in 0..10000" {
		t.Fatalf("negative keep_last_checkpoints error = %v", err)
	}
	excessive := int64(10001)
	base.KeepLastCheckpoints = &excessive
	if _, err := ResolveParameters(base); err == nil || err.Error() != "keep_last_checkpoints must be in 0..10000" {
		t.Fatalf("excessive keep_last_checkpoints error = %v", err)
	}
	limit := int64(10000)
	base.KeepLastCheckpoints = &limit
	if resolved, err := ResolveParameters(base); err != nil || resolved.KeepLastCheckpoints != 10000 {
		t.Fatalf("maximum keep_last_checkpoints = %d, error = %v", resolved.KeepLastCheckpoints, err)
	}
}

func TestResolveParametersValidatesParallelismRequest(t *testing.T) {
	base := Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001}
	for _, value := range []string{"", ParallelismAuto, ParallelismData, ParallelismHybridSharded, ParallelismFullySharded} {
		parameters := base
		parameters.Parallelism = value
		if _, err := ResolveParameters(parameters); err != nil {
			t.Fatalf("parallelism %q: %v", value, err)
		}
	}
	base.Parallelism = "magic"
	if _, err := ResolveParameters(base); err == nil || !strings.Contains(err.Error(), "unsupported parallelism") {
		t.Fatalf("invalid parallelism error = %v", err)
	}
}

func TestResolveParametersSupportsTokenAndEpochBudgets(t *testing.T) {
	tokenBudget := Parameters{Tokens: 101, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001}
	resolved, err := ResolveParameters(tokenBudget)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.RequestedTokens != 101 || resolved.Steps != 7 || resolved.PlannedTokenCapacity != 112 || !resolved.Data.RepeatUntilSteps {
		t.Fatalf("token budget = %+v", resolved)
	}
	for _, invalid := range []Parameters{
		{Tokens: 100, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001},
		{Tokens: 100, Epochs: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001},
		{BatchSize: 1, SequenceLength: 8, LearningRate: 0.001},
	} {
		if _, err := ResolvePlanningParameters(invalid); err == nil {
			t.Fatalf("invalid training budget accepted: %+v", invalid)
		}
	}
	epochBudget := Parameters{Epochs: 2, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001}
	if _, err := ResolveParameters(epochBudget); err == nil {
		t.Fatal("unresolved epoch budget accepted for execution")
	}
	planning, err := ResolvePlanningParameters(epochBudget)
	if err != nil || planning.Epochs != 2 {
		t.Fatalf("epoch planning = %+v, err = %v", planning, err)
	}
	resolved, err = ResolveParametersForSteps(epochBudget, 9)
	if err != nil || resolved.Steps != 9 || resolved.PlannedTokenCapacity != 144 {
		t.Fatalf("derived epoch budget = %+v, err = %v", resolved, err)
	}
}

func TestBalancedProfilePinsCorpusBalancedDataAndEvaluation(t *testing.T) {
	resolved, err := ResolveParameters(Parameters{Profile: BalancedProfile, Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.ProfileSchema != 1 || resolved.Data.Order != "corpus-balanced-shuffle-v1" || resolved.Evaluation == nil || resolved.Evaluation.Selection != "stratified-indexed-sample-v1" {
		t.Fatalf("balanced profile = %+v", resolved)
	}
}

func TestResolveParametersAcceptsContiguousTailEvaluation(t *testing.T) {
	resolved, err := ResolveParameters(Parameters{
		Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42,
		EvaluationSelection: "contiguous-tail-v1",
	})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Evaluation == nil || resolved.Evaluation.Selection != "contiguous-tail-v1" {
		t.Fatalf("evaluation policy = %+v", resolved.Evaluation)
	}
	bad := Parameters{Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, EvaluationSelection: "unknown"}
	if _, err := ResolveParameters(bad); err == nil {
		t.Fatal("unknown evaluation selection accepted")
	}
	bad.Profile = BalancedProfile
	bad.EvaluationSelection = "contiguous-tail-v1"
	if _, err := ResolveParameters(bad); err == nil {
		t.Fatal("balanced profile accepted contiguous-tail evaluation")
	}
}

func TestResolveParametersValidatesArtifactSelection(t *testing.T) {
	parameters := Parameters{Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42}
	resolved, err := ResolveParameters(parameters)
	if err != nil {
		t.Fatal(err)
	}
	// The default stays out of resolved JSON so existing run identities are unchanged.
	if encoded, err := json.Marshal(resolved); err != nil || resolved.ArtifactSelection != "" || strings.Contains(string(encoded), "artifact_selection") {
		t.Fatalf("default artifact selection = %q in %s: %v", resolved.ArtifactSelection, encoded, err)
	}
	parameters.ArtifactSelection = "final"
	if resolved, err = ResolveParameters(parameters); err != nil || resolved.ArtifactSelection != "final" {
		t.Fatalf("final artifact selection = %q: %v", resolved.ArtifactSelection, err)
	}
	parameters.ArtifactSelection = "best"
	if _, err := ResolveParameters(parameters); err == nil || !strings.Contains(err.Error(), "artifact_selection must be final or omitted") {
		t.Fatalf("unknown artifact selection: %v", err)
	}
}

func TestWeightedProfilePinsDeclaredCorpusWeights(t *testing.T) {
	parameters := Parameters{Profile: WeightedProfile, Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42, CorpusWeights: map[string]uint64{"corpus-a": 3, "corpus-b": 1}}
	resolved, err := ResolveParameters(parameters)
	if err != nil {
		t.Fatal(err)
	}
	if resolved.ProfileSchema != 1 || resolved.Data.Order != "corpus-weighted-shuffle-v1" || !reflect.DeepEqual(resolved.Data.CorpusWeights, parameters.CorpusWeights) {
		t.Fatalf("weighted profile = %+v", resolved)
	}
	parameters.Profile = BalancedProfile
	if _, err := ResolveParameters(parameters); err == nil {
		t.Fatal("balanced profile accepted corpus_weights")
	}
}

func TestNumberedProfileAliasesResolveToCanonicalNames(t *testing.T) {
	for legacy, canonical := range map[string]string{
		"causal-pretrain-v1": ShuffledProfile,
		"causal-pretrain-v2": BalancedProfile,
		"causal-pretrain-v3": WeightedProfile,
	} {
		parameters := Parameters{Profile: legacy, Steps: 10, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 42}
		if canonical == WeightedProfile {
			parameters.CorpusWeights = map[string]uint64{"corpus": 1}
		}
		resolved, err := ResolveParameters(parameters)
		if err != nil {
			t.Fatalf("alias %s: %v", legacy, err)
		}
		if resolved.Profile != canonical || resolved.ProfileSchema != ProfileSchema {
			t.Fatalf("alias %s resolved as %s schema %d", legacy, resolved.Profile, resolved.ProfileSchema)
		}
	}
	legacy := ResolvedParameters{Profile: "causal-pretrain-v3", ProfileSchema: 3}
	canonical := NormalizeResolvedParameters(legacy)
	if canonical.Profile != WeightedProfile || canonical.ProfileSchema != ProfileSchema {
		t.Fatalf("persisted profile normalization = %+v", canonical)
	}
}

func TestRecordPartitionPinsAndExcludesHeldOutRecords(t *testing.T) {
	var texts []string
	for index := 0; index < 100; index++ {
		texts = append(texts, fmt.Sprintf("record-%03d", index))
	}
	inputs := []Input{writeTrainingShard(t, texts)}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 16, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	progressCalls := 0
	first, err := NewRecordPartitionWithProgress(inputs, parameters, func(PartitionProgress) { progressCalls++ })
	if err != nil {
		t.Fatal(err)
	}
	if progressCalls != 0 {
		t.Fatalf("indexed evaluation scanned the corpus and reported %d progress events", progressCalls)
	}
	second, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(first.Evaluation, second.Evaluation) || first.Evaluation.Records != 1 || first.Evaluation.TokenTargets == 0 || len(first.Evaluation.SHA256) != 64 {
		t.Fatalf("evaluation evidence = %+v / %+v", first.Evaluation, second.Evaluation)
	}
	trainingSource, err := first.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	trainingIDs := map[string]bool{}
	if err := trainingSource.Stream(context.Background(), func(value Record) error { trainingIDs[value.SelectionID] = true; return nil }); err != nil {
		t.Fatal(err)
	}
	evaluationIDs := map[string]bool{}
	if err := first.EvaluationRecords().Stream(context.Background(), func(value Record) error { evaluationIDs[value.SelectionID] = true; return nil }); err != nil {
		t.Fatal(err)
	}
	if len(trainingIDs) != 99 || len(evaluationIDs) != 1 {
		t.Fatalf("partition sizes = training %d, evaluation %d", len(trainingIDs), len(evaluationIDs))
	}
	for key := range evaluationIDs {
		if trainingIDs[key] {
			t.Fatalf("held-out record %s appears in training", key)
		}
	}
	want := int64(len(trainingIDs)*(len(texts[0])+1) - 1)
	if targets, err := first.TrainingByteTargets(context.Background()); err != nil || targets != want {
		t.Fatalf("training targets = %d, err = %v, want %d", targets, err, want)
	}
}

func TestTrainingByteTargetsMatchContinuousPacking(t *testing.T) {
	for _, tc := range []struct {
		name   string
		texts  []string
		epochs int64
		want   int64
	}{
		{"one byte predicts EOS", []string{"a"}, 1, 1},
		{"EOS in final partial window", []string{"abcdefghi"}, 1, 9},
		{"across records and epochs", []string{"ab", "cd"}, 2, 11},
	} {
		t.Run(tc.name, func(t *testing.T) {
			zero := 0.0
			parameters, err := ResolveParameters(Parameters{
				Steps: 1, Epochs: tc.epochs, BatchSize: 1, SequenceLength: 8,
				LearningRate: 0.001, EvaluationFraction: &zero,
			})
			if err != nil {
				t.Fatal(err)
			}
			partition, err := NewRecordPartition([]Input{writeTrainingShard(t, tc.texts)}, parameters)
			if err != nil {
				t.Fatal(err)
			}
			targets, err := partition.TrainingByteTargets(context.Background())
			if err != nil || targets != tc.want {
				t.Fatalf("training targets = %d, err = %v, want %d", targets, err, tc.want)
			}
			steps, err := partition.TrainingSteps(context.Background())
			if err != nil || steps != (targets+7)/8 {
				t.Fatalf("packed steps = %d, err = %v for %d targets", steps, err, targets)
			}
		})
	}
}

func TestRecordPartitionContiguousTailSplitsOneCanonicalRecord(t *testing.T) {
	input := writeTrainingShard(t, []string{"abcdefghij"})
	fraction := 0.2
	maxRecords := 1
	maxBytes := int64(100)
	parameters, err := ResolveParameters(Parameters{
		Steps: 1, BatchSize: 1, SequenceLength: 4, LearningRate: 0.001, Seed: 42,
		EvaluationSelection: "contiguous-tail-v1", EvaluationFraction: &fraction,
		EvaluationMaxRecords: &maxRecords, EvaluationMaxBytes: &maxBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{input}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	if partition.Evaluation.Records != 1 || partition.Evaluation.TextBytes != 2 || partition.Evaluation.TokenTargets != 2 {
		t.Fatalf("evaluation = %+v", partition.Evaluation)
	}
	var trainingText, evaluationText string
	training, err := partition.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	if err := training.Stream(context.Background(), func(value Record) error { trainingText += value.Text; return nil }); err != nil {
		t.Fatal(err)
	}
	if err := partition.EvaluationRecords().Stream(context.Background(), func(value Record) error { evaluationText += value.Text; return nil }); err != nil {
		t.Fatal(err)
	}
	if trainingText != "abcdefgh" || evaluationText != "ij" {
		t.Fatalf("partition text = training %q, evaluation %q", trainingText, evaluationText)
	}
	summary := partition.SelectionSummary()
	if summary.HeldOutRecords != 0 || summary.PartiallyHeldOutRecords != 1 {
		t.Fatalf("selection summary = %+v", summary)
	}
	snapshot := partition.Preflight(strings.Repeat("a", 64), parameters, false)
	restored, err := NewRecordPartitionFromPreflight(context.Background(), []Input{input}, parameters, byteCodec{}, "causal-language-modeling", ConversationTransform{}, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	var restoredTraining string
	restoredSource, err := restored.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	if err := restoredSource.Stream(context.Background(), func(value Record) error { restoredTraining += value.Text; return nil }); err != nil {
		t.Fatal(err)
	}
	if restoredTraining != trainingText || restored.Evaluation != partition.Evaluation {
		t.Fatalf("restored partition = training %q evaluation %+v", restoredTraining, restored.Evaluation)
	}
}

func TestRecordFiltersApplyToPartitionTargetsAndTrainingStream(t *testing.T) {
	input := writeTrainingRows(t, []shard.Row{
		{SHA256: record.TextHash("keep"), Kind: record.KindPretrain, Text: "keep", Source: "source-a", SourceName: "project-a", License: "CC-BY-4.0", Lang: "en", Date: "2024", Tokens: 1},
		{SHA256: record.TextHash("keep unset"), Kind: record.KindPretrain, Text: "keep unset", Source: "source-a", SourceName: "project-a", License: "CC-BY-4.0", Date: "2024", Tokens: 1},
		{SHA256: record.TextHash("wrong language"), Kind: record.KindPretrain, Text: "wrong language", Source: "source-a", SourceName: "project-a", License: "CC-BY-4.0", Lang: "fr", Date: "2024", Tokens: 1},
		{SHA256: record.TextHash("wrong license"), Kind: record.KindPretrain, Text: "wrong license", Source: "source-a", SourceName: "project-a", License: "GPL-2.0-only", Lang: "en", Date: "2024", Tokens: 1},
	})
	input.Corpus = "example"
	input.RecordFilter = &corpus.RecordFilterPolicy{
		Schema:  corpus.RecordFilterSchema,
		Global:  &corpus.RecordFilter{Languages: &corpus.ValueFilter{Include: []string{"en"}, IncludeUnset: true}},
		Corpora: map[string]corpus.RecordFilter{"example": {Licenses: &corpus.ValueFilter{Include: []string{"CC-BY-*"}}, Date: &corpus.DateFilter{From: "2020"}}},
	}
	zeroFraction := 0.0
	zeroRecords := 0
	zeroBytes := int64(0)
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, EvaluationSelection: "lowest-sha256-v1", EvaluationFraction: &zeroFraction, EvaluationMaxRecords: &zeroRecords, EvaluationMaxBytes: &zeroBytes})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{input}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	source, err := partition.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	if err := source.Stream(context.Background(), func(value Record) error {
		texts = append(texts, value.Text)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	sort.Strings(texts)
	if !reflect.DeepEqual(texts, []string{"keep", "keep unset"}) {
		t.Fatalf("filtered training texts = %v", texts)
	}
	summary := partition.SelectionSummary()
	if summary.InputRecords != 4 || summary.IncludedRecords != 2 || summary.SkippedRecords != 2 || summary.HeldOutRecords != 0 {
		t.Fatalf("selection summary = %+v", summary)
	}
	if !reflect.DeepEqual(summary.IncludedLicenses, map[string]int64{"CC-BY-4.0": 2}) || !reflect.DeepEqual(summary.SkippedLicenses, map[string]int64{"CC-BY-4.0": 1, "GPL-2.0-only": 1}) {
		t.Fatalf("selection license counts = included %v, skipped %v", summary.IncludedLicenses, summary.SkippedLicenses)
	}
	snapshot := partition.Preflight(strings.Repeat("a", 64), parameters, false)
	if err := snapshot.Validate(); err != nil || !reflect.DeepEqual(snapshot.SelectionSummary, summary) {
		t.Fatalf("preflight selection summary = %+v, err = %v", snapshot.SelectionSummary, err)
	}
	if targets, err := CountByteTargets(context.Background(), []Input{input}); err != nil || targets != int64(len("keep")+len("keep unset")+1) {
		t.Fatalf("filtered byte targets = %d, err = %v", targets, err)
	}
}

type countingTokenCodec struct {
	counts  int
	encodes int
}

func (codec *countingTokenCodec) Count(text string) int {
	codec.counts++
	return len([]byte(text))
}

func (codec *countingTokenCodec) Encode(text string) []int {
	codec.encodes++
	return byteCodec{}.Encode(text)
}
func (*countingTokenCodec) Decode(tokens []int) string { return byteCodec{}.Decode(tokens) }

func TestCausalCapacityCountsWithoutMaterializingTokenIDs(t *testing.T) {
	codec := &countingTokenCodec{}
	source := &trackedEpochSource{records: []Record{{Text: strings.Repeat("a", 32)}, {Text: strings.Repeat("b", 32)}}}
	epochs, err := minimumEpochsForSequences(context.Background(), source, codec, "causal-language-modeling", ConversationTransform{}, 8, 4, 4, nil)
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 1 || codec.counts != 1 || codec.encodes != 0 {
		t.Fatalf("epochs = %d, tokenizer counts/encodes = %d/%d; causal capacity should stop after counting the first record", epochs, codec.counts, codec.encodes)
	}
}

func TestRecordPartitionTokenizesAndCachesOnlySelectedRecords(t *testing.T) {
	texts := make([]string, 1000)
	for index := range texts {
		texts[index] = fmt.Sprintf("record-%04d", index)
	}
	input := writeTrainingShard(t, texts)
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 16, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	codec := &countingTokenCodec{}
	partition, err := NewRecordPartitionContextWithTokenizer(context.Background(), []Input{input}, parameters, codec, nil)
	if err != nil {
		t.Fatal(err)
	}
	if codec.counts != int(partition.Evaluation.Records) || codec.counts != 10 {
		t.Fatalf("tokenizer calls = %d, evaluation records = %d", codec.counts, partition.Evaluation.Records)
	}
	if err := os.Remove(input.Path); err != nil {
		t.Fatal(err)
	}
	var cached int
	if err := partition.EvaluationRecords().Stream(context.Background(), func(Record) error {
		cached++
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if cached != codec.counts {
		t.Fatalf("cached evaluation records = %d, want %d", cached, codec.counts)
	}
}

func TestRecordPartitionHonorsCanceledContext(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"one", "two"})}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := NewRecordPartitionContext(ctx, inputs, parameters, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("partition cancellation error = %v", err)
	}
}

func TestRecordPartitionReportsScanProgress(t *testing.T) {
	inputs := []Input{
		writeTrainingShard(t, []string{"one", "two"}),
		writeTrainingShard(t, []string{"three"}),
	}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, EvaluationSelection: "lowest-sha256-v1"})
	if err != nil {
		t.Fatal(err)
	}
	var events []PartitionProgress
	if _, err := NewRecordPartitionWithProgress(inputs, parameters, func(event PartitionProgress) {
		events = append(events, event)
	}); err != nil {
		t.Fatal(err)
	}
	if len(events) != 2 {
		t.Fatalf("progress events = %+v", events)
	}
	last := events[len(events)-1]
	if last.CurrentShard != 2 || last.TotalShards != 2 || last.Records != 3 || last.Bytes != last.TotalBytes || last.TotalBytes <= 0 {
		t.Fatalf("final progress = %+v", last)
	}
}

func TestCanonicalRecordSourceIsDeterministicAndComplete(t *testing.T) {
	inputs := []Input{
		writeTrainingShard(t, []string{"one", "two", "three"}),
		writeTrainingShard(t, []string{"four", "five", "six"}),
	}
	buffer := 2
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, ShuffleBufferRecords: &buffer})
	if err != nil {
		t.Fatal(err)
	}
	first := collectRecords(t, inputs, parameters)
	second := collectRecords(t, inputs, parameters)
	if !reflect.DeepEqual(first, second) || len(first) != 6 {
		t.Fatalf("first = %v, second = %v", first, second)
	}
	parameters.Seed = 43
	third := collectRecords(t, inputs, parameters)
	if reflect.DeepEqual(first, third) {
		t.Fatalf("different seed produced the same order: %v", first)
	}
	sorted := append([]string(nil), first...)
	other := append([]string(nil), third...)
	sort.Strings(sorted)
	sort.Strings(other)
	if !reflect.DeepEqual(sorted, other) {
		t.Fatalf("record sets differ: %v, %v", sorted, other)
	}
}

func TestTokenBudgetCanonicalRecordSourceRepeatsUntilConsumerStops(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"one", "two"})}
	parameters, err := ResolveParameters(Parameters{Tokens: 128, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	source, err := NewCanonicalRecordSource(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	stop := errors.New("enough records")
	var records int
	err = source.Stream(context.Background(), func(Record) error {
		records++
		if records == 5 {
			return stop
		}
		return nil
	})
	if !errors.Is(err, stop) || records != 5 {
		t.Fatalf("repeating stream stopped after %d records with %v", records, err)
	}
}

func TestIndexedEvaluationAppliesFiltersDuringStreamingWithoutCorpusScan(t *testing.T) {
	var rows []shard.Row
	for index := 0; index < 100; index++ {
		language := "en"
		if index%2 == 0 {
			language = "fr"
		}
		text := fmt.Sprintf("record-%03d", index)
		rows = append(rows, shard.Row{SHA256: record.TextHash(text), Kind: record.KindPretrain, Text: text, Source: "fixture", License: "CC0-1.0", Lang: language, Tokens: 1})
	}
	input := writeTrainingRows(t, rows)
	input.Corpus = "example"
	input.RecordFilter = &corpus.RecordFilterPolicy{Schema: corpus.RecordFilterSchema, Global: &corpus.RecordFilter{Languages: &corpus.ValueFilter{Include: []string{"en"}}}}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	progressCalls := 0
	partition, err := NewRecordPartitionWithProgress([]Input{input}, parameters, func(PartitionProgress) { progressCalls++ })
	if err != nil {
		t.Fatal(err)
	}
	if progressCalls != 0 {
		t.Fatalf("indexed evaluation scanned the filtered corpus and reported %d progress events", progressCalls)
	}
	source, err := partition.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	if err := source.Stream(context.Background(), func(value Record) error {
		if !strings.HasSuffix(value.Text, "1") && !strings.HasSuffix(value.Text, "3") && !strings.HasSuffix(value.Text, "5") && !strings.HasSuffix(value.Text, "7") && !strings.HasSuffix(value.Text, "9") {
			t.Fatalf("filter admitted non-English row %q", value.Text)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestBalancedRecordSourceInterleavesDeclaredCorpora(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: BalancedProfile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	source, err := NewCanonicalRecordSource([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	var corpora []string
	if err := source.Stream(context.Background(), func(value Record) error {
		corpora = append(corpora, value.Corpus)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	want := []string{"corpus-a", "corpus-b", "corpus-a", "corpus-b", "corpus-a", "corpus-b", "corpus-a", "corpus-b"}
	if !reflect.DeepEqual(corpora, want) {
		t.Fatalf("corpus order = %v, want %v", corpora, want)
	}
}

func TestBalancedRecordSourceAccountsForTokenLength(t *testing.T) {
	first := writeTrainingShard(t, []string{strings.Repeat("a", 20), strings.Repeat("a", 20)})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b", "b", "b", "b", "b", "b"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: BalancedProfile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42})
	if err != nil {
		t.Fatal(err)
	}
	source, err := NewCanonicalRecordSource([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	var corpora []string
	if err := source.Stream(context.Background(), func(value Record) error {
		corpora = append(corpora, value.Corpus)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(corpora) < 4 || !reflect.DeepEqual(corpora[:4], []string{"corpus-a", "corpus-b", "corpus-b", "corpus-b"}) {
		t.Fatalf("token-balanced prefix = %v", corpora)
	}
}

func TestWeightedRecordSourceHonorsTokenRatios(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: WeightedProfile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, CorpusWeights: map[string]uint64{"corpus-a": 3, "corpus-b": 1}})
	if err != nil {
		t.Fatal(err)
	}
	source, err := NewCanonicalRecordSource([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	var corpora []string
	if err := source.Stream(context.Background(), func(value Record) error {
		corpora = append(corpora, value.Corpus)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if len(corpora) < 5 || !reflect.DeepEqual(corpora[:5], []string{"corpus-a", "corpus-b", "corpus-a", "corpus-a", "corpus-a"}) {
		t.Fatalf("weighted corpus prefix = %v", corpora)
	}
}

func TestWeightedRecordSourcePreservesRatiosAfterCorpusExhaustion(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4", "a5", "a6"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb", "bc"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: WeightedProfile, Steps: 1, Epochs: 2, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, CorpusWeights: map[string]uint64{"corpus-a": 3, "corpus-b": 1}})
	if err != nil {
		t.Fatal(err)
	}
	source, err := NewCanonicalRecordSource([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[string]int{}
	if err := source.Stream(context.Background(), func(value Record) error {
		counts[value.Corpus]++
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if counts["corpus-a"] != 12 || counts["corpus-b"] != 4 {
		t.Fatalf("weighted multi-pass corpus counts = %v, want corpus-a:12 corpus-b:4", counts)
	}
}

func TestBalancedEvaluationIncludesEveryCorpus(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4"})
	second.Corpus = "corpus-b"
	fraction := 0.5
	maximum := 4
	parameters, err := ResolveParameters(Parameters{Profile: BalancedProfile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, EvaluationFraction: &fraction, EvaluationMaxRecords: &maximum})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	if err := partition.EvaluationRecords().Stream(context.Background(), func(value Record) error {
		seen[value.Corpus]++
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if seen["corpus-a"] != 2 || seen["corpus-b"] != 2 {
		t.Fatalf("stratified evaluation = %v", seen)
	}
}

func TestCanonicalRecordSourceHonorsByteBound(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"one", "two", "three"})}
	bufferRecords := 100
	bufferBytes := int64(1)
	parameters, err := ResolveParameters(Parameters{
		Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001,
		Seed: 42, ShuffleBufferRecords: &bufferRecords, ShuffleBufferBytes: &bufferBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	got := collectRecords(t, inputs, parameters)
	want := []string{record.TextHash("one"), record.TextHash("two"), record.TextHash("three")}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("byte-bounded order = %v, want %v", got, want)
	}
}

func TestCountByteTargetsUsesUTF8BytesAndEOS(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"A", "é"})}
	// [A, EOS, 0xc3, 0xa9, EOS] has four next-token targets.
	targets, err := CountByteTargets(context.Background(), inputs)
	if err != nil {
		t.Fatal(err)
	}
	if targets != 4 {
		t.Fatalf("byte targets = %d, want 4", targets)
	}
}

func TestByteTargetsAndRecordSourceRepeatExactEpochs(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"A", "é"})}
	oneEpoch, err := CountByteTargets(context.Background(), inputs)
	if err != nil {
		t.Fatal(err)
	}
	targets, err := ByteTargetsForEpochs(oneEpoch, 2)
	if err != nil {
		t.Fatal(err)
	}
	// Each epoch contains five tokens including EOS. Across two continuous
	// epochs only the first token lacks a prediction target: 5*2-1 = 9.
	if targets != 9 {
		t.Fatalf("two-epoch targets = %d, want 9", targets)
	}
	parameters, err := ResolveParameters(Parameters{Epochs: 2, Steps: 1, BatchSize: 1, SequenceLength: 16, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	got := collectRecords(t, inputs, parameters)
	if len(got) != 4 {
		t.Fatalf("two-epoch record count = %d, want 4: %v", len(got), got)
	}
}

func TestTrainingStepCapacityAccountsForHeldOutRecords(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{strings.Repeat("a", 20), strings.Repeat("b", 20)})}
	parameters, err := ResolveParameters(Parameters{Steps: 3, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	steps, sufficient, err := partition.TrainingStepCapacity(context.Background(), 3)
	if err != nil {
		t.Fatal(err)
	}
	if sufficient || steps != 2 {
		t.Fatalf("capacity = %d, sufficient = %t; want 2, false", steps, sufficient)
	}
	if steps, sufficient, err = partition.TrainingStepCapacity(context.Background(), 2); err != nil || !sufficient || steps != 2 {
		t.Fatalf("bounded capacity = %d, sufficient = %t, err = %v", steps, sufficient, err)
	}
	if steps, err = partition.TrainingSteps(context.Background()); err != nil || steps != 2 {
		t.Fatalf("derived steps = %d, err = %v", steps, err)
	}
}

func TestMinimumEpochsForStepsExpandsFiniteTokenBudgetStream(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{strings.Repeat("a", 20), strings.Repeat("b", 20)})}
	parameters, err := ResolveParameters(Parameters{Tokens: 48, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	partition, epochs, err := partition.WithMinimumEpochsForSteps(context.Background(), parameters.Steps)
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 2 {
		t.Fatalf("minimum epochs = %d, want 2", epochs)
	}
	steps, sufficient, err := partition.TrainingStepCapacity(context.Background(), parameters.Steps)
	if err != nil || !sufficient || steps != parameters.Steps {
		t.Fatalf("expanded capacity = %d, sufficient = %t, err = %v", steps, sufficient, err)
	}
}

func TestMinimumEpochsForStepsReportsCapacityProgress(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{strings.Repeat("a", 20), strings.Repeat("b", 20)})}
	parameters, err := ResolveParameters(Parameters{Tokens: 48, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	var events []CapacityProgress
	_, epochs, err := partition.WithMinimumEpochsForStepsProgress(context.Background(), parameters.Steps, func(event CapacityProgress) {
		events = append(events, event)
	})
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 2 || len(events) < 4 {
		t.Fatalf("epochs = %d, progress = %+v", epochs, events)
	}
	if events[0].CurrentPass != 1 || events[0].CompletedPasses != 0 || events[0].Records != 0 || events[0].RequiredSequences != parameters.Steps*parameters.BatchSize {
		t.Fatalf("first progress = %+v", events[0])
	}
	last := events[len(events)-1]
	if !last.Complete || !last.Sufficient || last.CurrentPass != 2 || last.Records == 0 || last.Sequences != last.RequiredSequences {
		t.Fatalf("final progress = %+v", last)
	}
}

type trackedEpochSource struct {
	records  []Record
	calls    map[int64]int
	visits   map[int64]int
	errEpoch int64
	err      error
}

func (source *trackedEpochSource) streamEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if source.calls == nil {
		source.calls = map[int64]int{}
	}
	if source.visits == nil {
		source.visits = map[int64]int{}
	}
	source.calls[epoch]++
	if source.err != nil && epoch == source.errEpoch {
		return source.err
	}
	for _, record := range source.records {
		if err := ctx.Err(); err != nil {
			return err
		}
		source.visits[epoch]++
		if err := consume(record); err != nil {
			return err
		}
	}
	return nil
}

func capacityTestMinimum(ctx context.Context, source epochRecordSource, sequenceLength, requested int64, progress func(CapacityProgress)) (int64, error) {
	return minimumEpochsForSequences(ctx, source, byteCodec{}, "causal-language-modeling", ConversationTransform{}, int(sequenceLength), requested, requested, progress)
}

func TestMinimumEpochsIncrementalCapacityOnePass(t *testing.T) {
	source := &trackedEpochSource{records: []Record{{Text: strings.Repeat("a", 8)}}}
	epochs, err := capacityTestMinimum(context.Background(), source, 4, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 1 || source.calls[0] != 1 || source.visits[0] != 1 {
		t.Fatalf("epochs = %d, calls = %v, visits = %v", epochs, source.calls, source.visits)
	}
}

func TestMinimumEpochsIncrementalCapacityRequiresExactlySixPasses(t *testing.T) {
	source := &trackedEpochSource{records: []Record{{Text: "abc"}}}
	var events []CapacityProgress
	epochs, err := capacityTestMinimum(context.Background(), source, 4, 6, func(event CapacityProgress) {
		events = append(events, event)
	})
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 6 {
		t.Fatalf("minimum epochs = %d, want 6", epochs)
	}
	for epoch := int64(0); epoch < 6; epoch++ {
		if source.calls[epoch] != 1 || source.visits[epoch] != 1 {
			t.Fatalf("epoch %d calls = %d, visits = %d; completed epochs must not be rescanned", epoch+1, source.calls[epoch], source.visits[epoch])
		}
	}
	var fifthInsufficient, sixthSufficient bool
	for index, event := range events {
		if index > 0 && (event.Records < events[index-1].Records || event.Sequences < events[index-1].Sequences || event.CurrentPass < events[index-1].CurrentPass) {
			t.Fatalf("non-monotonic progress at %d: previous=%+v current=%+v", index, events[index-1], event)
		}
		fifthInsufficient = fifthInsufficient || event.PassComplete && event.CompletedPasses == 5 && !event.Sufficient && event.Sequences == 5
		sixthSufficient = sixthSufficient || event.Complete && event.CurrentPass == 6 && event.Sufficient && event.Sequences == 6
	}
	if !fifthInsufficient || !sixthSufficient {
		t.Fatalf("progress did not prove insufficient fifth and sufficient sixth passes: %+v", events)
	}
}

func TestMinimumEpochsPreservesContinuousPackingAcrossPasses(t *testing.T) {
	// Each pass contributes two tokens including EOS. Continuous packing needs
	// three passes to produce one full four-token sequence plus a final partial;
	// flushing a partial at every pass would incorrectly choose two.
	source := &trackedEpochSource{records: []Record{{Text: "a"}}}
	epochs, err := capacityTestMinimum(context.Background(), source, 4, 2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if epochs != 3 {
		t.Fatalf("minimum epochs = %d, want 3", epochs)
	}
}

type recordingEpochSource struct {
	source epochRecordSource
	counts map[int64]map[string]int
}

func (source *recordingEpochSource) streamEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	if source.counts == nil {
		source.counts = map[int64]map[string]int{}
	}
	source.counts[epoch] = map[string]int{}
	return source.source.streamEpoch(ctx, epoch, func(record Record) error {
		source.counts[epoch][record.Corpus]++
		return consume(record)
	})
}

func TestMinimumEpochsPreservesWeightedEpochExhaustion(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4", "a5", "a6"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "ba", "bb", "bc"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: WeightedProfile, Steps: 7, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, CorpusWeights: map[string]uint64{"corpus-a": 3, "corpus-b": 1}})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{first, second}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	value, err := NewCanonicalRecordSourceWithTokenizer(partition.inputs, partition.parameters, partition.codec)
	if err != nil {
		t.Fatal(err)
	}
	recorder := &recordingEpochSource{source: value.(*canonicalRecordSource)}
	epochs, err := minimumEpochsForSequences(context.Background(), recorder, partition.codec, partition.objective, partition.conversation, int(partition.parameters.SequenceLength), 7, 7, nil)
	if err != nil {
		t.Fatal(err)
	}
	if epochs < 2 {
		t.Fatalf("minimum epochs = %d, want multiple weighted passes", epochs)
	}
	for epoch := int64(0); epoch < epochs-1; epoch++ {
		if got := recorder.counts[epoch]; got["corpus-a"] != 6 || got["corpus-b"] != 2 {
			t.Fatalf("weighted epoch %d counts = %v, want corpus-a:6 corpus-b:2", epoch+1, got)
		}
	}
}

func TestWeightedCapacityCountsEachConsumedRecordOnce(t *testing.T) {
	first := writeTrainingShard(t, []string{"a1", "a2", "a3", "a4"})
	first.Corpus = "corpus-a"
	second := writeTrainingShard(t, []string{"b1", "b2", "b3", "b4"})
	second.Corpus = "corpus-b"
	parameters, err := ResolveParameters(Parameters{Profile: WeightedProfile, Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 42, CorpusWeights: map[string]uint64{"corpus-a": 1, "corpus-b": 1}})
	if err != nil {
		t.Fatal(err)
	}
	codec := &countingTokenCodec{}
	value, err := NewCanonicalRecordSourceWithTokenizer([]Input{first, second}, parameters, codec)
	if err != nil {
		t.Fatal(err)
	}
	recorder := &recordingEpochSource{source: value.(*canonicalRecordSource)}
	if _, err := minimumEpochsForSequences(context.Background(), recorder, codec, "causal-language-modeling", ConversationTransform{}, int(parameters.SequenceLength), 1, 1, nil); err != nil {
		t.Fatal(err)
	}
	consumed := 0
	for _, counts := range recorder.counts {
		for _, count := range counts {
			consumed += count
		}
	}
	if codec.counts != consumed {
		t.Fatalf("tokenizer counts = %d, consumed records = %d; capacity planning counted a record more than once", codec.counts, consumed)
	}
}

func TestMinimumEpochsIncrementalCapacityIsDeterministic(t *testing.T) {
	run := func() (int64, []CapacityProgress) {
		source := &trackedEpochSource{records: []Record{{Text: "abc"}}}
		var events []CapacityProgress
		epochs, err := capacityTestMinimum(context.Background(), source, 4, 6, func(event CapacityProgress) {
			events = append(events, event)
		})
		if err != nil {
			t.Fatal(err)
		}
		return epochs, events
	}
	firstEpochs, firstEvents := run()
	secondEpochs, secondEvents := run()
	if firstEpochs != secondEpochs || !reflect.DeepEqual(firstEvents, secondEvents) {
		t.Fatalf("incremental capacity differs across runs: %d %+v / %d %+v", firstEpochs, firstEvents, secondEpochs, secondEvents)
	}
}

func TestMinimumEpochsIncrementalCapacityPropagatesCancellationAndErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := capacityTestMinimum(ctx, &trackedEpochSource{records: []Record{{Text: "abc"}}}, 4, 2, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation error = %v, want context canceled", err)
	}
	sentinel := errors.New("stream failed")
	if _, err := capacityTestMinimum(context.Background(), &trackedEpochSource{records: []Record{{Text: "abc"}}, err: sentinel, errEpoch: 1}, 4, 3, nil); !errors.Is(err, sentinel) {
		t.Fatalf("stream error = %v, want sentinel", err)
	}
}

func TestMinimumEpochsIncrementalCapacityMatchesFiniteStreamSemantics(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"alpha", "bravo bravo", "charlie", "delta delta delta"})}
	parameters, err := ResolveParameters(Parameters{Tokens: 160, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001, Seed: 19})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	wantEpochs := int64(0)
	for epochs := int64(1); epochs <= 20; epochs++ {
		candidate := partition
		candidate.parameters.Epochs = epochs
		_, sufficient, err := candidate.TrainingStepCapacity(context.Background(), parameters.Steps)
		if err != nil {
			t.Fatal(err)
		}
		if sufficient {
			wantEpochs = epochs
			break
		}
	}
	resolved, gotEpochs, err := partition.WithMinimumEpochsForSteps(context.Background(), parameters.Steps)
	if err != nil {
		t.Fatal(err)
	}
	if gotEpochs != wantEpochs {
		t.Fatalf("incremental epochs = %d, finite-stream reference = %d", gotEpochs, wantEpochs)
	}
	gotSequences, _, err := resolved.trainingSequenceCapacity(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	reference := partition
	reference.parameters.Epochs = wantEpochs
	wantSequences, _, err := reference.trainingSequenceCapacity(context.Background(), 0)
	if err != nil {
		t.Fatal(err)
	}
	if gotSequences != wantSequences {
		t.Fatalf("incremental capacity = %d sequences, finite-stream reference = %d", gotSequences, wantSequences)
	}
}

func TestPreflightPreservesIndexedEvaluationOrder(t *testing.T) {
	var texts []string
	for i := 0; i < 40; i++ {
		texts = append(texts, fmt.Sprintf("record %d", i))
	}
	inputs := []Input{writeTrainingShard(t, texts[:20]), writeTrainingShard(t, texts[20:])}
	inputs[0].Corpus, inputs[1].Corpus = "first", "second"
	fraction := 0.5
	for _, selection := range []string{"indexed-sample-v1", "stratified-indexed-sample-v1"} {
		t.Run(selection, func(t *testing.T) {
			parameters, err := ResolveParameters(Parameters{
				Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7,
				EvaluationSelection: selection, EvaluationFraction: &fraction,
			})
			if err != nil {
				t.Fatal(err)
			}
			fresh, err := NewRecordPartition(inputs, parameters)
			if err != nil {
				t.Fatal(err)
			}
			snapshot := fresh.Preflight(strings.Repeat("a", 64), parameters, false)
			restored, err := NewRecordPartitionFromPreflight(context.Background(), inputs, parameters, byteCodec{}, "causal-language-modeling", ConversationTransform{}, snapshot)
			if err != nil {
				t.Fatal(err)
			}
			want := collectRecordSource(t, fresh.EvaluationRecords(), nil)
			got := collectRecordSource(t, restored.EvaluationRecords(), nil)
			if !reflect.DeepEqual(got, want) {
				t.Fatal("restoring preflight changed the indexed evaluation stream")
			}
		})
	}
}

func TestStagePreflightReconstructsTheSamePartition(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"alpha record", "beta record", "gamma record", "delta record"})}
	fraction := 0.5
	maxRecords := 2
	maxBytes := int64(1024)
	parameters, err := ResolveParameters(Parameters{
		Steps: 2, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7,
		EvaluationFraction: &fraction, EvaluationMaxRecords: &maxRecords, EvaluationMaxBytes: &maxBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	snapshot := partition.Preflight(strings.Repeat("a", 64), parameters, false)
	restored, err := NewRecordPartitionFromPreflight(context.Background(), inputs, parameters, byteCodec{}, "causal-language-modeling", ConversationTransform{}, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	if restored.Evaluation != partition.Evaluation {
		t.Fatalf("restored evaluation = %+v, want %+v", restored.Evaluation, partition.Evaluation)
	}
	originalSource, err := partition.TrainingRecords()
	originalRecords := collectRecordSource(t, originalSource, err)
	restoredSource, err := restored.TrainingRecords()
	restoredRecords := collectRecordSource(t, restoredSource, err)
	if !reflect.DeepEqual(originalRecords, restoredRecords) {
		t.Fatalf("restored training records differ: %+v / %+v", originalRecords, restoredRecords)
	}
	snapshot.SelectedRecords = append(snapshot.SelectedRecords, snapshot.SelectedRecords[0])
	if _, err := NewRecordPartitionFromPreflight(context.Background(), inputs, parameters, byteCodec{}, "causal-language-modeling", ConversationTransform{}, snapshot); err == nil {
		t.Fatal("duplicate preflight selection was accepted")
	}
}

func TestStagePreflightRecordsCorporaEliminatedByFilters(t *testing.T) {
	filtered := writeTrainingRows(t, []shard.Row{{
		SHA256: record.TextHash("filtered"), Kind: record.KindPretrain, Text: "filtered", Source: "fixture", License: "CC0-1.0", Lang: "fr", Tokens: 1,
	}})
	filtered.Corpus = "filtered-corpus"
	filtered.RecordFilter = &corpus.RecordFilterPolicy{Schema: corpus.RecordFilterSchema, Global: &corpus.RecordFilter{Languages: &corpus.ValueFilter{Include: []string{"en"}}}}
	retained := writeTrainingShard(t, []string{"retained one", "retained two"})
	retained.Corpus = "retained-corpus"
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7, EvaluationSelection: "lowest-sha256-v1"})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{filtered, retained}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	if got := partition.ZeroEligibleCorpora(); !reflect.DeepEqual(got, []string{"filtered-corpus"}) {
		t.Fatalf("zero eligible corpora = %v", got)
	}
	snapshot := partition.Preflight(strings.Repeat("a", 64), parameters, false)
	if snapshot.EligibleRecords["filtered-corpus"] != 0 || snapshot.EligibleRecords["retained-corpus"] != 1 {
		t.Fatalf("eligible records = %v", snapshot.EligibleRecords)
	}
	restored, err := NewRecordPartitionFromPreflight(context.Background(), []Input{filtered, retained}, parameters, byteCodec{}, "causal-language-modeling", ConversationTransform{}, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	if got := restored.ZeroEligibleCorpora(); !reflect.DeepEqual(got, []string{"filtered-corpus"}) {
		t.Fatalf("restored zero eligible corpora = %v", got)
	}
	snapshot.EligibleRecords["retained-corpus"] = -1
	if err := snapshot.Validate(); err == nil {
		t.Fatal("negative eligible record count was accepted")
	}
}

func collectRecordSource(t *testing.T, source RecordSource, err error) []string {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
	var records []string
	if err := source.Stream(context.Background(), func(value Record) error {
		records = append(records, value.SelectionID)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return records
}

func TestTrainingStepCapacityAccountsForRecordFilters(t *testing.T) {
	input := writeTrainingRows(t, []shard.Row{
		{SHA256: record.TextHash(strings.Repeat("k", 20)), Kind: record.KindPretrain, Text: strings.Repeat("k", 20), Source: "fixture", License: "CC0-1.0", Lang: "en", Tokens: 1},
		{SHA256: record.TextHash(strings.Repeat("x", 200)), Kind: record.KindPretrain, Text: strings.Repeat("x", 200), Source: "fixture", License: "CC0-1.0", Lang: "fr", Tokens: 1},
	})
	input.Corpus = "example"
	input.RecordFilter = &corpus.RecordFilterPolicy{Schema: corpus.RecordFilterSchema, Global: &corpus.RecordFilter{Languages: &corpus.ValueFilter{Include: []string{"en"}}}}
	zeroFraction, zeroRecords, zeroBytes := 0.0, 0, int64(0)
	parameters, err := ResolveParameters(Parameters{
		Steps: 4, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7,
		EvaluationFraction: &zeroFraction, EvaluationMaxRecords: &zeroRecords, EvaluationMaxBytes: &zeroBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartition([]Input{input}, parameters)
	if err != nil {
		t.Fatal(err)
	}
	steps, sufficient, err := partition.TrainingStepCapacity(context.Background(), 4)
	if err != nil {
		t.Fatal(err)
	}
	if sufficient || steps != 3 {
		t.Fatalf("filtered capacity = %d, sufficient = %t; want 3, false", steps, sufficient)
	}
}

func TestTrainingStepCapacityAccountsForAssistantLossMasks(t *testing.T) {
	payload, err := record.EncodeConversation(record.Conversation{Messages: []record.Message{{Role: "user", Content: strings.Repeat("u", 20)}, {Role: "assistant", Content: strings.Repeat("a", 20)}}})
	if err != nil {
		t.Fatal(err)
	}
	input := writeTrainingRows(t, []shard.Row{{SHA256: record.TextHash(payload), Kind: record.KindConversation, Text: payload, Source: "fixture", License: "CC0-1.0", Tokens: 1}})
	zeroFraction, zeroRecords, zeroBytes := 0.0, 0, int64(0)
	parameters, err := ResolveParameters(Parameters{
		Steps: 3, BatchSize: 1, SequenceLength: 16, LearningRate: 0.001, Seed: 7,
		EvaluationFraction: &zeroFraction, EvaluationMaxRecords: &zeroRecords, EvaluationMaxBytes: &zeroBytes,
	})
	if err != nil {
		t.Fatal(err)
	}
	partition, err := NewRecordPartitionContextWithTransform(context.Background(), []Input{input}, parameters, byteCodec{}, "assistant-response-modeling", ConversationTransform{Template: ConversationTemplateUserAssistantV1, SupervisedRoles: []string{"assistant"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	steps, sufficient, err := partition.TrainingStepCapacity(context.Background(), 3)
	if err != nil {
		t.Fatal(err)
	}
	if sufficient || steps != 2 {
		t.Fatalf("assistant capacity = %d, sufficient = %t; want 2, false", steps, sufficient)
	}
}

func TestWorkerProtocolStreamsBeginRecordsEndAndValidatesOutput(t *testing.T) {
	inputs := []Input{writeTrainingShard(t, []string{"one", "two"})}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	var encoded bytes.Buffer
	begin := WorkerBegin{RunID: "run", Stage: "pretrain", Objective: "causal-language-modeling", ArchitectureSHA256: strings.Repeat("a", 64), Architecture: json.RawMessage(`{"family":"decoder-transformer"}`), Parameters: parameters}
	partition, err := NewRecordPartition(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	trainingSource, err := partition.TrainingRecords()
	if err != nil {
		t.Fatal(err)
	}
	if err := WriteWorkerInput(context.Background(), &encoded, begin, trainingSource, partition.EvaluationRecords()); err != nil {
		t.Fatal(err)
	}
	var kinds []string
	var decodedBegin WorkerBegin
	scanner := bufio.NewScanner(bytes.NewReader(encoded.Bytes()))
	for scanner.Scan() {
		var frame WorkerInputFrame
		if err := json.Unmarshal(scanner.Bytes(), &frame); err != nil {
			t.Fatal(err)
		}
		kinds = append(kinds, frame.Kind)
		if frame.Begin != nil {
			decodedBegin = *frame.Begin
		}
	}
	if !reflect.DeepEqual(kinds, []string{"begin", "evaluation_record", "record", "end"}) {
		t.Fatalf("frame kinds = %v", kinds)
	}
	if !reflect.DeepEqual(decodedBegin, begin) {
		t.Fatalf("worker begin lost compose settings:\n got  %+v\n want %+v", decodedBegin, begin)
	}

	output := "{\"kind\":\"event\",\"schema\":1,\"event\":{\"kind\":\"progress\",\"step\":1}}\n" +
		"{\"kind\":\"complete\",\"schema\":1,\"observation\":{\"simulated\":false,\"steps\":1,\"consumed_tokens\":8,\"artifacts\":[]}}\n"
	count := 0
	if err := ReadWorkerOutput(strings.NewReader(output), func(WorkerOutputFrame) error { count++; return nil }); err != nil {
		t.Fatal(err)
	}
	if count != 2 {
		t.Fatalf("output frames = %d", count)
	}
	if err := ReadWorkerOutput(strings.NewReader(`{"kind":"complete","schema":2,"observation":{}}`+"\n"), func(WorkerOutputFrame) error { return nil }); err == nil {
		t.Fatal("unsupported protocol schema accepted")
	}
	if err := ReadWorkerOutput(strings.NewReader(`{"kind":"event","schema":1,"event":{"kind":"mystery"}}`+"\n"), func(WorkerOutputFrame) error { return nil }); err == nil {
		t.Fatal("unsupported event kind accepted")
	}
}

func TestWorkerInputStopsTrainingRecordsAfterTargetSignal(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{RunID: "run", Stage: "pretrain", Objective: "causal-language-modeling", Parameters: parameters}
	stop := make(chan struct{})
	streamed := 0
	records := recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
		for position := 0; position < 100; position++ {
			if err := consume(Record{ID: fmt.Sprintf("record-%d", position), Text: "training text"}); err != nil {
				return err
			}
			streamed++
			if position == 0 {
				close(stop)
			}
		}
		return nil
	})
	var encoded bytes.Buffer
	if err := writeWorkerInputUntil(context.Background(), &encoded, begin, records, nil, stop); err != nil {
		t.Fatal(err)
	}
	if streamed != 1 {
		t.Fatalf("streamed %d records after target signal, want 1", streamed)
	}
	if !strings.Contains(encoded.String(), `"kind":"end"`) {
		t.Fatalf("worker stream did not terminate cleanly: %s", encoded.String())
	}
}

func TestEvaluateOnlyWorkerInputSendsOnlyHeldOutRecords(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	begin := workerBeginFromRequest(Request{RunID: "evaluate", Stage: "pretrain", Objective: "causal-language-modeling", Parameters: parameters, EvaluateOnly: true})
	records := recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
		return consume(Record{ID: "training", Text: "training text"})
	})
	evaluation := recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
		return consume(Record{ID: "held-out", Text: "held-out text"})
	})
	var encoded bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &encoded, begin, records, evaluation); err != nil {
		t.Fatal(err)
	}
	var kinds []string
	for _, line := range strings.Split(strings.TrimSpace(encoded.String()), "\n") {
		var frame WorkerInputFrame
		if err := json.Unmarshal([]byte(line), &frame); err != nil {
			t.Fatal(err)
		}
		kinds = append(kinds, frame.Kind)
		if frame.Begin != nil && !frame.Begin.EvaluateOnly {
			t.Fatalf("begin frame dropped evaluate_only: %s", line)
		}
	}
	if strings.Join(kinds, ",") != "begin,evaluation_record,end" {
		t.Fatalf("evaluate-only input frames = %v", kinds)
	}
}

func TestResolveParametersPinsGradientAccumulation(t *testing.T) {
	resolved, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 8, GradientAccumulation: 4, SequenceLength: 16, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.GradientAccumulation != 4 || resolved.PlannedTokenCapacity != 256 {
		t.Fatalf("resolved accumulation = %+v", resolved)
	}
	defaults, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 2, SequenceLength: 8, LearningRate: 0.001})
	if err != nil || defaults.GradientAccumulation != 1 {
		t.Fatalf("default accumulation = %+v, err=%v", defaults, err)
	}
	for _, accumulation := range []int64{-1, 3, 9} {
		_, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 8, GradientAccumulation: accumulation, SequenceLength: 8, LearningRate: 0.001})
		if err == nil {
			t.Fatalf("accepted accumulation %d for batch 8", accumulation)
		}
	}
}

func TestResolveParametersPinsExecutionControls(t *testing.T) {
	resolved, err := ResolveParameters(Parameters{
		Steps: 2, BatchSize: 2, SequenceLength: 16, LearningRate: 0.001,
		ComputePrecision: "bfloat16", ActivationCheckpointing: true, Compile: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.ComputePrecision != "bfloat16" || !resolved.ActivationCheckpointing || !resolved.Compile {
		t.Fatalf("execution controls = %+v", resolved)
	}
	defaults, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001})
	if err != nil || defaults.ComputePrecision != "auto" {
		t.Fatalf("default execution controls = %+v, err=%v", defaults, err)
	}
	if _, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, ComputePrecision: "fp8"}); err == nil {
		t.Fatal("accepted unsupported compute precision")
	}
}

func TestResolveParametersPinsDistributionPolicy(t *testing.T) {
	resolved, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, DistributionPolicy: "distributable"})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.DistributionPolicy != "distributable" {
		t.Fatalf("distribution policy = %q", resolved.DistributionPolicy)
	}
	if _, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, DistributionPolicy: "trust-me"}); err == nil {
		t.Fatal("accepted unsupported distribution policy")
	}
}

func TestResolveParametersPinsOptimizerAndWarmdownSchedule(t *testing.T) {
	warmdown := int64(40)
	minimum := 0.0
	resolved, err := ResolveParameters(Parameters{
		Steps: 100, BatchSize: 8, SequenceLength: 128, LearningRate: 0.001,
		Optimizer: "muon-adamw", Schedule: "warmup-stable-warmdown",
		WarmdownSteps: &warmdown, MinimumRateRatio: &minimum,
	})
	if err != nil {
		t.Fatal(err)
	}
	if resolved.Optimizer.Name != "muon-adamw" || resolved.Schedule.Name != "warmup-stable-warmdown" || resolved.Schedule.WarmdownSteps != 40 || resolved.Schedule.MinimumRateRatio != 0 {
		t.Fatalf("resolved recipe = %+v / %+v", resolved.Optimizer, resolved.Schedule)
	}
	for _, parameters := range []Parameters{
		{Steps: 10, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Optimizer: "unknown"},
		{Steps: 10, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Schedule: "unknown"},
		{Steps: 10, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Schedule: "warmup-stable-warmdown", WarmupSteps: testInt64Pointer(6), WarmdownSteps: testInt64Pointer(5)},
	} {
		if _, err := ResolveParameters(parameters); err == nil {
			t.Fatalf("invalid recipe accepted: %+v", parameters)
		}
	}
}

func testInt64Pointer(value int64) *int64 { return &value }

func TestValidateBatchTopologyUsesPhysicalMicroBatch(t *testing.T) {
	parameters := ResolvedParameters{BatchSize: 64, GradientAccumulation: 4}
	if err := ValidateBatchTopology(parameters, 8); err != nil {
		t.Fatal(err)
	}
	if err := ValidateBatchTopology(parameters, 32); err == nil {
		t.Fatal("accepted a world size larger than the global micro-batch")
	}
	parameters.GradientAccumulation = 8
	if err := ValidateBatchTopology(parameters, 8); err != nil {
		t.Fatal(err)
	}
	if err := ValidateBatchTopology(parameters, 4); err != nil {
		t.Fatal(err)
	}
}

func TestPreparedSequencesAreDeterministicallyPartitionedByNode(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13, 14, 15, 16, 17}, LossMask: make([]bool, 9), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	seen := map[int64]PreparedSequence{}
	for node := 0; node < 2; node++ {
		var encoded bytes.Buffer
		begin := WorkerBegin{
			Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: node,
			Parallelism: Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneNodeLocal},
		}
		if err := WriteWorkerInput(context.Background(), &encoded, begin, staticRecordSource{record}, nil); err != nil {
			t.Fatal(err)
		}
		decoder := json.NewDecoder(&encoded)
		boundaries := 0
		for {
			var frame WorkerInputFrame
			if err := decoder.Decode(&frame); err != nil {
				if errors.Is(err, io.EOF) {
					break
				}
				t.Fatal(err)
			}
			if frame.Kind == "sequence" {
				if _, duplicate := seen[frame.Sequence.Ordinal]; duplicate {
					t.Fatalf("sequence %d assigned to more than one node", frame.Sequence.Ordinal)
				}
				seen[frame.Sequence.Ordinal] = *frame.Sequence
			}
			if frame.Kind == "micro_batch_end" {
				boundaries++
			}
		}
		if boundaries != 1 {
			t.Fatalf("node %d received %d optimizer boundaries, want 1", node, boundaries)
		}
	}
	if len(seen) != 4 {
		t.Fatalf("prepared partitions cover %d sequences, want 4", len(seen))
	}
	if !reflect.DeepEqual(seen[0].Tokens, []int{10, 11, 12}) || !reflect.DeepEqual(seen[3].Tokens, []int{16, 17, 2}) {
		t.Fatalf("prepared packing changed canonical sequence order: %+v", seen)
	}
	for ordinal, sequence := range seen {
		if sequence.Consumption["corpus"] != 2 {
			t.Fatalf("sequence %d consumption = %+v", ordinal, sequence.Consumption)
		}
	}
}

func TestPreparedSequencesAllowPartialFinalGlobalBatch(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13, 14, 15, 16, 17, 18}, LossMask: make([]bool, 10), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	seen := map[int64]bool{}
	for node := 0; node < 2; node++ {
		var encoded bytes.Buffer
		begin := WorkerBegin{
			Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: node,
			Parallelism: Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneNodeLocal},
		}
		if err := WriteWorkerInput(context.Background(), &encoded, begin, staticRecordSource{record}, nil); err != nil {
			t.Fatal(err)
		}
		decoder := json.NewDecoder(&encoded)
		boundaries := 0
		ended := false
		for {
			var frame WorkerInputFrame
			if err := decoder.Decode(&frame); err != nil {
				if errors.Is(err, io.EOF) {
					break
				}
				t.Fatal(err)
			}
			switch frame.Kind {
			case "sequence":
				if seen[frame.Sequence.Ordinal] {
					t.Fatalf("sequence %d assigned to more than one node", frame.Sequence.Ordinal)
				}
				seen[frame.Sequence.Ordinal] = true
			case "micro_batch_end":
				boundaries++
			case "end":
				ended = true
			}
		}
		if boundaries != 1 {
			t.Fatalf("node %d received %d complete global-batch boundaries, want 1", node, boundaries)
		}
		if !ended {
			t.Fatalf("node %d did not receive the end frame", node)
		}
	}
	if len(seen) != 5 {
		t.Fatalf("prepared partitions cover %d real sequences, want 5 real sequences plus 3 worker-padded slots", len(seen))
	}
}

func TestPreparedSequencesRejectInsufficientFinalGlobalBatch(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13, 14, 15, 16}, LossMask: make([]bool, 8), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism: Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneNodeLocal},
	}
	err = WriteWorkerInput(context.Background(), io.Discard, begin, staticRecordSource{record}, nil)
	if err == nil || !strings.Contains(err.Error(), "produced 4 sequences; at least 5 are required") {
		t.Fatalf("insufficient prepared stream error = %v", err)
	}
}

type refusingRecordSource struct{}

func (refusingRecordSource) Stream(context.Context, func(Record) error) error {
	return errors.New("record source should not be reopened")
}

func TestFinalCheckpointVerificationDoesNotReplayTrainingRecords(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{Parameters: parameters, Resume: &WorkerResume{Step: parameters.Steps}}
	var output bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &output, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(output.String(), `"kind":"record"`) || !strings.Contains(output.String(), `"kind":"end"`) {
		t.Fatalf("finalization stream = %s", output.String())
	}
}

func TestPreparedSequenceCacheReplaysVerifiedChunks(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13}, LossMask: []bool{true, true, true, true, true}, Corpus: "corpus"}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism:            Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedIdentity: strings.Repeat("a", 64), PreparedBOMSHA256: strings.Repeat("f", 64),
	}
	stale := filepath.Join(begin.PreparedCacheDirectory, begin.PreparedIdentity, ".node-0-interrupted")
	if err := os.MkdirAll(stale, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stale, "partial"), []byte("incomplete"), 0o600); err != nil {
		t.Fatal(err)
	}
	var first bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &first, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(stale); !os.IsNotExist(err) {
		t.Fatalf("interrupted cache still exists: %v", err)
	}
	var second bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &second, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
	if first.String() != second.String() {
		t.Fatalf("cached worker stream differs\nfirst: %s\nsecond: %s", first.String(), second.String())
	}
	chunks, err := filepath.Glob(filepath.Join(begin.PreparedCacheDirectory, begin.PreparedIdentity, "node-0", "chunk-*.bin"))
	if err != nil || len(chunks) != 1 {
		t.Fatalf("chunks = %v, err=%v", chunks, err)
	}
	if err := os.WriteFile(chunks[0], []byte("tampered\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := WriteWorkerInput(context.Background(), io.Discard, begin, refusingRecordSource{}, nil); err == nil || !strings.Contains(err.Error(), "digest differs") {
		t.Fatalf("tampered prepared cache error = %v", err)
	}
}

func TestPreparedSequenceCompactEncodingRoundTrips(t *testing.T) {
	sequence := PreparedSequence{
		Ordinal: 42, Tokens: []int{1, 200, 3, 4000, 5},
		LossMask:    []bool{true, false, true, true},
		Consumption: map[string]int64{"code/example": 2, "science/example": 1},
	}
	encoded, err := encodePreparedSequence(sequence)
	if err != nil {
		t.Fatal(err)
	}
	legacy, err := json.Marshal(sequence)
	if err != nil {
		t.Fatal(err)
	}
	if len(encoded) >= len(legacy) {
		t.Fatalf("compact sequence is %d bytes, legacy JSON is %d", len(encoded), len(legacy))
	}
	var decoded PreparedSequence
	chunk := append([]byte(preparedChunkMagic), encoded...)
	rows, first, last, err := decodePreparedChunk(bytes.NewReader(chunk), func(value PreparedSequence) error {
		decoded = value
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if rows != 1 || first != sequence.Ordinal || last != sequence.Ordinal || !reflect.DeepEqual(decoded, sequence) {
		t.Fatalf("compact round trip rows=%d first=%d last=%d sequence=%+v", rows, first, last, decoded)
	}
}

func TestPreparedSequenceResumeStartsAfterCheckpointBoundary(t *testing.T) {
	originalChunkLimit := preparedChunkLimit
	preparedChunkLimit = 80
	t.Cleanup(func() { preparedChunkLimit = originalChunkLimit })
	parameters, err := ResolveParameters(Parameters{Steps: 3, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	tokens := make([]int, 24)
	for index := range tokens {
		tokens[index] = index + 10
	}
	record := Record{ID: "one", Tokens: tokens, LossMask: make([]bool, len(tokens)+1), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism:            Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedIdentity: strings.Repeat("d", 64), PreparedBOMSHA256: strings.Repeat("f", 64),
	}
	if err := WriteWorkerInput(context.Background(), io.Discard, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	chunks, err := filepath.Glob(filepath.Join(begin.PreparedCacheDirectory, begin.PreparedIdentity, "node-0", "chunk-*.bin"))
	if err != nil || len(chunks) < 2 {
		t.Fatalf("indexed chunks = %v, err=%v", chunks, err)
	}
	prefix, err := os.ReadFile(chunks[0])
	if err != nil {
		t.Fatal(err)
	}
	prefix[len(prefix)-1] ^= 0xff
	if err := os.WriteFile(chunks[0], prefix, 0o600); err != nil {
		t.Fatal(err)
	}
	begin.Resume = &WorkerResume{Step: 2}
	var output bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &output, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
	var ordinals []int64
	decoder := json.NewDecoder(&output)
	boundaries := 0
	for {
		var frame WorkerInputFrame
		if err := decoder.Decode(&frame); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			t.Fatal(err)
		}
		if frame.Kind == "sequence" {
			ordinals = append(ordinals, frame.Sequence.Ordinal)
		}
		if frame.Kind == "micro_batch_end" {
			boundaries++
		}
	}
	if !reflect.DeepEqual(ordinals, []int64{8, 9}) || boundaries != 1 {
		t.Fatalf("resumed prepared stream ordinals=%v boundaries=%d", ordinals, boundaries)
	}
}

func TestPreparedSequenceCacheBindsRunBOM(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism:            Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedIdentity: strings.Repeat("e", 64), PreparedBOMSHA256: strings.Repeat("a", 64),
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13}, LossMask: []bool{true, true, true, true, true}, Corpus: "corpus"}
	if err := WriteWorkerInput(context.Background(), io.Discard, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	begin.PreparedBOMSHA256 = strings.Repeat("b", 64)
	if err := WriteWorkerInput(context.Background(), io.Discard, begin, refusingRecordSource{}, nil); err == nil || !strings.Contains(err.Error(), "Run BOM binding differs") {
		t.Fatalf("mismatched Run BOM error = %v", err)
	}
}

func TestPreparedSequenceCachePreservesPartialGlobalBatchBoundary(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 2, BatchSize: 8, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	tokens := make([]int, 27)
	for index := range tokens {
		tokens[index] = index + 10
	}
	record := Record{ID: "one", Tokens: tokens, LossMask: make([]bool, 28), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism:            Parallelism{WorldSize: 4, GPUsPerNode: 2, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedIdentity: strings.Repeat("c", 64), PreparedBOMSHA256: strings.Repeat("f", 64),
	}
	var first bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &first, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	var second bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &second, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
	if first.String() != second.String() {
		t.Fatalf("cached partial worker stream differs\nfirst: %s\nsecond: %s", first.String(), second.String())
	}
	if boundaries := strings.Count(second.String(), `"kind":"micro_batch_end"`); boundaries != 1 {
		t.Fatalf("cached partial worker stream has %d complete boundaries, want 1", boundaries)
	}
}

func TestPreparedSequenceCacheAllowsEmptySecondaryPartition(t *testing.T) {
	parameters, err := ResolveParametersForSteps(Parameters{Epochs: 1, BatchSize: 2, SequenceLength: 2, LearningRate: 0.001}, 1)
	if err != nil {
		t.Fatal(err)
	}
	// The first window has no supervised targets. Only node 0 owns a sequence.
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13}, LossMask: []bool{false, false, false, true, true}, Corpus: "corpus"}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 1,
		Parallelism:            Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedIdentity: strings.Repeat("c", 64), PreparedBOMSHA256: strings.Repeat("f", 64),
	}
	var first, retry bytes.Buffer
	if err := WriteWorkerInput(t.Context(), &first, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	if ready, err := preparedCacheReady(begin); err != nil || !ready {
		t.Fatalf("empty secondary cache ready=%t err=%v", ready, err)
	}
	if err := WriteWorkerInput(t.Context(), &retry, begin, refusingRecordSource{}, nil); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(first.Bytes(), retry.Bytes()) || strings.Contains(retry.String(), `"kind":"sequence"`) || strings.Contains(retry.String(), `"kind":"micro_batch_end"`) {
		t.Fatalf("unexpected secondary stream: %s", retry.String())
	}

	// Two global sequences would require a real sequence on node 1.
	begin.PreparedCacheDirectory = t.TempDir()
	writer, err := newPreparedCacheWriter(begin.PreparedCacheDirectory, begin.PreparedIdentity, begin.PreparedBOMSHA256, 1, 2, 1, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Abort()
	if err := writer.Commit(2); err != nil {
		t.Fatal(err)
	}
	if _, err := preparedCacheReady(begin); err == nil {
		t.Fatal("accepted a missing local sequence")
	}
}

func TestPreparedSequenceCacheStopsAtByteLimit(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	begin := WorkerBegin{
		Parameters: parameters, Tokenizer: TokenizerSpec{EOSID: 2}, DataNodeRank: 0,
		Parallelism:            Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal},
		PreparedCacheDirectory: t.TempDir(), PreparedCacheMaxBytes: 1, PreparedIdentity: strings.Repeat("b", 64), PreparedBOMSHA256: strings.Repeat("f", 64),
	}
	record := Record{ID: "one", Tokens: []int{10, 11, 12, 13}, LossMask: []bool{true, true, true, true, true}, Corpus: "corpus"}
	if err := WriteWorkerInput(context.Background(), io.Discard, begin, staticRecordSource{record}, nil); err != nil {
		t.Fatal(err)
	}
	manifest := filepath.Join(begin.PreparedCacheDirectory, begin.PreparedIdentity, "node-0", "MANIFEST.json")
	if _, err := os.Stat(manifest); !os.IsNotExist(err) {
		t.Fatalf("byte-limited prepared cache was committed: %v", err)
	}
}

func collectRecords(t *testing.T, inputs []Input, parameters ResolvedParameters) []string {
	t.Helper()
	source, err := NewCanonicalRecordSource(inputs, parameters)
	if err != nil {
		t.Fatal(err)
	}
	var result []string
	if err := source.Stream(context.Background(), func(record Record) error {
		result = append(result, record.ID)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	return result
}

func writeTrainingShard(t *testing.T, texts []string) Input {
	t.Helper()
	rows := make([]shard.Row, 0, len(texts))
	for _, text := range texts {
		rows = append(rows, shard.Row{SHA256: record.TextHash(text), Kind: record.KindPretrain, Text: text, Source: "fixture", License: "CC0-1.0", Tokens: 1})
	}
	return writeTrainingRows(t, rows)
}

func writeTrainingRows(t *testing.T, rows []shard.Row) Input {
	t.Helper()
	var encoded bytes.Buffer
	writer := parquet.NewGenericWriter[shard.Row](&encoded)
	if _, err := writer.Write(rows); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	data := encoded.Bytes()
	digestArray := sha256.Sum256(data)
	digest := hex.EncodeToString(digestArray[:])
	path := filepath.Join(t.TempDir(), digest+".parquet")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return Input{Path: path, SHA256: digest, Bytes: int64(len(data)), Records: int64(len(rows))}
}

func TestEvaluationSeedHoldsOutTheSameRecordsAcrossTrainingSeeds(t *testing.T) {
	var texts []string
	for index := 0; index < 40; index++ {
		texts = append(texts, fmt.Sprintf("record %d", index))
	}
	inputs := []Input{writeTrainingShard(t, texts[:20]), writeTrainingShard(t, texts[20:])}
	inputs[0].Corpus, inputs[1].Corpus = "first", "second"
	limit, fraction := 5, 0.5
	for _, selection := range []string{"indexed-sample-v1", "stratified-indexed-sample-v1", "lowest-sha256-v1"} {
		heldOut := func(seed uint64, evaluationSeed *uint64) EvaluationSet {
			t.Helper()
			parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: seed,
				EvaluationSelection: selection, EvaluationFraction: &fraction, EvaluationMaxRecords: &limit, EvaluationSeed: evaluationSeed})
			if err != nil {
				t.Fatal(err)
			}
			partition, err := NewRecordPartition(inputs, parameters)
			if err != nil {
				t.Fatal(err)
			}
			return partition.Evaluation
		}
		// Without an evaluation seed, each training seed holds out its own records, as before.
		if heldOut(1, nil).SHA256 == heldOut(2, nil).SHA256 {
			t.Fatalf("%s: training seeds 1 and 2 held out the same records", selection)
		}
		// With one, runs that shuffle differently hold out the same records.
		nine := uint64(9)
		first, second := heldOut(1, &nine), heldOut(2, &nine)
		if first.SHA256 != second.SHA256 || first.Seed != 9 || first.Records == 0 {
			t.Fatalf("%s: held out %+v and %+v", selection, first, second)
		}
	}
}
