// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bytes"
	"container/heap"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
)

type Record struct {
	SelectionID    string               `json:"selection_id"`
	ID             string               `json:"id"`
	Text           string               `json:"text"`
	Conversation   *record.Conversation `json:"conversation,omitempty"`
	Source         string               `json:"source"`
	License        string               `json:"license"`
	Language       string               `json:"language,omitempty"`
	Corpus         string               `json:"corpus,omitempty"`
	Tokens         []int                `json:"tokens,omitempty"`
	LossMask       []bool               `json:"loss_mask,omitempty"`
	decodeErr      error
	tokenCount     int
	tokensCounted  bool
	preparedTokens []int
}

type RecordPartition struct {
	Evaluation        EvaluationSet
	selected          map[string]bool
	evaluationSplits  map[string]int64
	eligibleRecords   map[string]int64
	selectionSummary  RecordSelectionSummary
	evaluationRecords []Record
	inputs            []Input
	parameters        ResolvedParameters
	codec             TokenCodec
	objective         string
	conversation      ConversationTransform
}

// RecordSelectionSummary records the result of applying stage record filters.
// IncludedRecords includes held-out evaluation records; the records available
// to the trainer are therefore IncludedRecords minus HeldOutRecords.
type RecordSelectionSummary struct {
	InputRecords            int64            `json:"input_records"`
	IncludedRecords         int64            `json:"included_records"`
	SkippedRecords          int64            `json:"skipped_records"`
	HeldOutRecords          int64            `json:"held_out_records,omitempty"`
	PartiallyHeldOutRecords int64            `json:"partially_held_out_records,omitempty"`
	IncludedLicenses        map[string]int64 `json:"included_licenses,omitempty"`
	SkippedLicenses         map[string]int64 `json:"skipped_licenses,omitempty"`
}

const (
	StagePreflightKind   = "openwaldo-stage-preflight"
	StagePreflightSchema = 3
)

type EvaluationSplit struct {
	SelectionID string `json:"selection_id"`
	ByteOffset  int64  `json:"byte_offset"`
}

// StagePreflight is the immutable result of deterministic record partitioning.
// The model run BOM pins the serialized artifact.
type StagePreflight struct {
	Kind             string                 `json:"kind"`
	Schema           int                    `json:"schema"`
	IdentitySHA256   string                 `json:"identity_sha256"`
	Evaluation       EvaluationSet          `json:"evaluation"`
	SelectedRecords  []string               `json:"selected_records"`
	EvaluationSplits []EvaluationSplit      `json:"evaluation_splits,omitempty"`
	EligibleRecords  map[string]int64       `json:"eligible_records,omitempty"`
	SelectionSummary RecordSelectionSummary `json:"selection_summary,omitempty"`
	Parameters       ResolvedParameters     `json:"parameters"`
	CapacityVerified bool                   `json:"capacity_verified,omitempty"`
}

func (snapshot StagePreflight) Validate() error {
	if snapshot.Kind != StagePreflightKind || snapshot.Schema < 1 || snapshot.Schema > StagePreflightSchema {
		return fmt.Errorf("unsupported stage preflight artifact %q schema %d", snapshot.Kind, snapshot.Schema)
	}
	identity, err := hex.DecodeString(snapshot.IdentitySHA256)
	if err != nil || len(identity) != sha256.Size || snapshot.IdentitySHA256 != strings.ToLower(snapshot.IdentitySHA256) {
		return fmt.Errorf("stage preflight identity SHA-256 is invalid")
	}
	if int64(len(snapshot.SelectedRecords)) != snapshot.Evaluation.Records {
		return fmt.Errorf("stage preflight contains %d selected record IDs but declares %d", len(snapshot.SelectedRecords), snapshot.Evaluation.Records)
	}
	for index, key := range snapshot.SelectedRecords {
		if index > 0 && key <= snapshot.SelectedRecords[index-1] {
			return fmt.Errorf("stage preflight selected record IDs are not unique and sorted")
		}
	}
	for index, split := range snapshot.EvaluationSplits {
		if split.SelectionID == "" || split.ByteOffset <= 0 || index > 0 && split.SelectionID <= snapshot.EvaluationSplits[index-1].SelectionID {
			return fmt.Errorf("stage preflight evaluation splits are invalid")
		}
		position, found := slices.BinarySearch(snapshot.SelectedRecords, split.SelectionID)
		if !found || position < 0 {
			return fmt.Errorf("stage preflight evaluation split is not selected")
		}
	}
	if snapshot.Evaluation.Selection == "contiguous-tail-v1" && len(snapshot.EvaluationSplits) != 1 {
		return fmt.Errorf("stage preflight contiguous-tail evaluation requires one split")
	}
	for corpus, records := range snapshot.EligibleRecords {
		if strings.TrimSpace(corpus) == "" || records < 0 {
			return fmt.Errorf("stage preflight eligible record count is invalid")
		}
	}
	if err := snapshot.SelectionSummary.validate(); err != nil {
		return fmt.Errorf("stage preflight selection summary: %w", err)
	}
	return nil
}

// Preflight returns a portable snapshot of this partition. Selection IDs are
// sorted so the artifact has a stable identity independent of map iteration.
func (partition RecordPartition) Preflight(identity string, parameters ResolvedParameters, capacityVerified bool) StagePreflight {
	selected := make([]string, 0, len(partition.selected))
	for key := range partition.selected {
		selected = append(selected, key)
	}
	sort.Strings(selected)
	splits := make([]EvaluationSplit, 0, len(partition.evaluationSplits))
	for key, offset := range partition.evaluationSplits {
		splits = append(splits, EvaluationSplit{SelectionID: key, ByteOffset: offset})
	}
	sort.Slice(splits, func(i, j int) bool { return splits[i].SelectionID < splits[j].SelectionID })
	return StagePreflight{
		Kind: StagePreflightKind, Schema: StagePreflightSchema, IdentitySHA256: identity,
		Evaluation: partition.Evaluation, SelectedRecords: selected, EvaluationSplits: splits, EligibleRecords: cloneRecordCounts(partition.eligibleRecords), SelectionSummary: partition.SelectionSummary(), Parameters: parameters,
		CapacityVerified: capacityVerified,
	}
}

// SelectionSummary returns a detached copy of the stage's filter accounting.
func (partition RecordPartition) SelectionSummary() RecordSelectionSummary {
	result := partition.selectionSummary
	result.IncludedLicenses = cloneRecordCounts(result.IncludedLicenses)
	result.SkippedLicenses = cloneRecordCounts(result.SkippedLicenses)
	return result
}

func (summary RecordSelectionSummary) validate() error {
	if summary.InputRecords == 0 && summary.IncludedRecords == 0 && summary.SkippedRecords == 0 && summary.HeldOutRecords == 0 && summary.PartiallyHeldOutRecords == 0 && len(summary.IncludedLicenses) == 0 && len(summary.SkippedLicenses) == 0 {
		return nil // Legacy schema-1 preflight without selection accounting.
	}
	if summary.InputRecords < 0 || summary.IncludedRecords < 0 || summary.SkippedRecords < 0 || summary.HeldOutRecords < 0 || summary.PartiallyHeldOutRecords < 0 || summary.IncludedRecords+summary.SkippedRecords != summary.InputRecords || summary.HeldOutRecords+summary.PartiallyHeldOutRecords > summary.IncludedRecords {
		return fmt.Errorf("record counts are inconsistent")
	}
	for label, values := range map[string]map[string]int64{"included": summary.IncludedLicenses, "skipped": summary.SkippedLicenses} {
		for license, records := range values {
			if strings.TrimSpace(license) == "" || records <= 0 {
				return fmt.Errorf("%s license count is invalid", label)
			}
		}
	}
	return nil
}

// ZeroEligibleCorpora returns selected corpora for which the stage filters and
// held-out partition leave no training records. A nil result means the pinned
// preflight predates this evidence and cannot determine that without a scan.
func (partition RecordPartition) ZeroEligibleCorpora() []string {
	if partition.eligibleRecords == nil {
		return nil
	}
	var corpora []string
	for corpus, records := range partition.eligibleRecords {
		if records == 0 {
			corpora = append(corpora, corpus)
		}
	}
	sort.Strings(corpora)
	return corpora
}

// EligibleRecords returns the post-filter, post-held-out training record count
// for each selected corpus, when that evidence is available.
func (partition RecordPartition) EligibleRecords() map[string]int64 {
	return cloneRecordCounts(partition.eligibleRecords)
}

func cloneRecordCounts(values map[string]int64) map[string]int64 {
	if values == nil {
		return nil
	}
	cloned := make(map[string]int64, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

// NewRecordPartitionFromPreflight reconstructs a partition by reading only
// the pinned held-out rows, avoiding a full metadata selection scan.
func NewRecordPartitionFromPreflight(ctx context.Context, inputs []Input, parameters ResolvedParameters, codec TokenCodec, objective string, conversation ConversationTransform, snapshot StagePreflight) (RecordPartition, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if codec == nil {
		return RecordPartition{}, fmt.Errorf("record partition requires a tokenizer")
	}
	if err := snapshot.Validate(); err != nil {
		return RecordPartition{}, err
	}
	ordered := orderedInputs(inputs)
	positions := make(map[string]int, len(ordered))
	for index, input := range ordered {
		if _, exists := positions[input.SHA256]; exists {
			return RecordPartition{}, fmt.Errorf("stage preflight has duplicate input shard %s", input.SHA256)
		}
		positions[input.SHA256] = index
	}
	selected := make([]evaluationCandidate, 0, len(snapshot.SelectedRecords))
	for _, key := range snapshot.SelectedRecords {
		separator := strings.LastIndexByte(key, ':')
		if separator != 64 {
			return RecordPartition{}, fmt.Errorf("stage preflight selected record ID is invalid")
		}
		inputPosition, ok := positions[key[:separator]]
		if !ok {
			return RecordPartition{}, fmt.Errorf("stage preflight selected record references an unknown shard")
		}
		row, err := strconv.ParseInt(key[separator+1:], 10, 64)
		if err != nil || row < 0 || row >= ordered[inputPosition].Records {
			return RecordPartition{}, fmt.Errorf("stage preflight selected record has an invalid row")
		}
		selected = append(selected, evaluationCandidate{key: key, corpus: ordered[inputPosition].Corpus, input: inputPosition, row: row})
	}
	splitOffsets := make(map[string]int64, len(snapshot.EvaluationSplits))
	for _, split := range snapshot.EvaluationSplits {
		splitOffsets[split.SelectionID] = split.ByteOffset
	}
	sizes, err := evaluationCandidateSizes(ctx, ordered, selected)
	if err != nil {
		return RecordPartition{}, err
	}
	var textBytes int64
	for index := range selected {
		selected[index].textBytes = sizes[selected[index].key]
		if offset, ok := splitOffsets[selected[index].key]; ok {
			if offset <= 0 || offset >= selected[index].textBytes {
				return RecordPartition{}, fmt.Errorf("stage preflight evaluation split offset is outside its record")
			}
			selected[index].textBytes -= offset
		}
		textBytes += selected[index].textBytes
	}
	records, tokenTargets, err := readEvaluationRecords(ctx, ordered, selected, splitOffsets, codec, objective, conversation)
	if err != nil {
		return RecordPartition{}, err
	}
	if IsIndexedEvaluationSelection(snapshot.Evaluation.Selection) {
		// Reads follow numeric row order. Match the fresh indexed partition's
		// selection ID order so a cache hit does not change evaluation batches.
		sort.Slice(records, func(i, j int) bool { return records[i].SelectionID < records[j].SelectionID })
	}
	hasher := sha256.New()
	selectedMap := make(map[string]bool, len(selected))
	for _, candidate := range selected {
		selectedMap[candidate.key] = true
		if offset, ok := splitOffsets[candidate.key]; ok {
			_, _ = fmt.Fprintf(hasher, "%s:%d\n", candidate.key, offset)
		} else {
			_, _ = fmt.Fprintln(hasher, candidate.key)
		}
	}
	evaluation := EvaluationSet{
		Selection: snapshot.Evaluation.Selection, Seed: snapshot.Evaluation.Seed,
		Records: int64(len(selected)), TokenTargets: tokenTargets, TextBytes: textBytes,
		SHA256: hex.EncodeToString(hasher.Sum(nil)),
	}
	if evaluation != snapshot.Evaluation {
		return RecordPartition{}, fmt.Errorf("stage preflight held-out evidence does not match the selected records")
	}
	return RecordPartition{
		Evaluation: evaluation, selected: selectedMap, evaluationSplits: splitOffsets, eligibleRecords: cloneRecordCounts(snapshot.EligibleRecords), selectionSummary: snapshot.SelectionSummary, evaluationRecords: records,
		inputs: ordered, parameters: parameters, codec: codec, objective: objective, conversation: conversation,
	}, nil
}

type PartitionProgress struct {
	CurrentShard int
	TotalShards  int
	Workers      int
	Records      int64
	Bytes        int64
	TotalBytes   int64
}

// CapacityProgress reports deterministic training-stream scans used to prove
// that a token-budget stage can supply its requested optimizer steps.
type CapacityProgress struct {
	CurrentPass       int64
	CompletedPasses   int64
	Records           int64
	Sequences         int64
	RequiredSequences int64
	PassComplete      bool
	Complete          bool
	Sufficient        bool
}

type evaluationCandidate struct {
	key       string
	corpus    string
	score     [32]byte
	input     int
	row       int64
	textBytes int64
}

type evaluationHeap []evaluationCandidate

func (values evaluationHeap) Len() int { return len(values) }
func (values evaluationHeap) Less(i, j int) bool {
	return bytes.Compare(values[i].score[:], values[j].score[:]) > 0
}
func (values evaluationHeap) Swap(i, j int)   { values[i], values[j] = values[j], values[i] }
func (values *evaluationHeap) Push(value any) { *values = append(*values, value.(evaluationCandidate)) }
func (values *evaluationHeap) Pop() any {
	old := *values
	last := old[len(old)-1]
	*values = old[:len(old)-1]
	return last
}

type evaluationScanResult struct {
	inputPosition    int
	records          int64
	skippedRecords   int64
	includedLicenses map[string]int64
	skippedLicenses  map[string]int64
	candidates       []evaluationCandidate
	err              error
}

func NewRecordPartition(inputs []Input, parameters ResolvedParameters) (RecordPartition, error) {
	return NewRecordPartitionContext(context.Background(), inputs, parameters, nil)
}

// NewRecordPartitionWithProgress deterministically selects held-out records
// while reporting metadata enumeration progress.
func NewRecordPartitionWithProgress(inputs []Input, parameters ResolvedParameters, progress func(PartitionProgress)) (RecordPartition, error) {
	return NewRecordPartitionContext(context.Background(), inputs, parameters, progress)
}

// NewRecordPartitionContext makes held-out metadata selection interruptible.
func NewRecordPartitionContext(ctx context.Context, inputs []Input, parameters ResolvedParameters, progress func(PartitionProgress)) (RecordPartition, error) {
	return NewRecordPartitionContextWithTokenizer(ctx, inputs, parameters, byteCodec{}, progress)
}

func NewRecordPartitionContextWithTokenizer(ctx context.Context, inputs []Input, parameters ResolvedParameters, codec TokenCodec, progress func(PartitionProgress)) (RecordPartition, error) {
	return NewRecordPartitionContextWithTokenizerAndObjective(ctx, inputs, parameters, codec, "causal-language-modeling", progress)
}

func NewRecordPartitionContextWithTokenizerAndObjective(ctx context.Context, inputs []Input, parameters ResolvedParameters, codec TokenCodec, objective string, progress func(PartitionProgress)) (RecordPartition, error) {
	return NewRecordPartitionContextWithTransform(ctx, inputs, parameters, codec, objective, ConversationTransform{}, progress)
}

func NewRecordPartitionContextWithTransform(ctx context.Context, inputs []Input, parameters ResolvedParameters, codec TokenCodec, objective string, conversation ConversationTransform, progress func(PartitionProgress)) (RecordPartition, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if codec == nil {
		return RecordPartition{}, fmt.Errorf("record partition requires a tokenizer")
	}
	ordered := orderedInputs(inputs)
	partition := RecordPartition{selected: make(map[string]bool), eligibleRecords: make(map[string]int64), inputs: ordered, parameters: parameters, codec: codec, objective: objective, conversation: conversation}
	for _, input := range ordered {
		partition.selectionSummary.InputRecords += input.Records
		if input.Corpus != "" {
			partition.eligibleRecords[input.Corpus] += 0
		}
	}
	policy := parameters.Evaluation
	if policy == nil {
		policy = &EvaluationPolicy{Selection: "none-v1"}
	}
	evaluationDisabled := policy.Fraction == 0 || policy.MaxRecords == 0 || policy.MaxBytes == 0
	if evaluationDisabled && (!inputsHaveRecordFilters(ordered) || IsIndexedEvaluationSelection(policy.Selection)) {
		if !inputsHaveRecordFilters(ordered) {
			for _, input := range ordered {
				if input.Corpus != "" {
					partition.eligibleRecords[input.Corpus] += input.Records
				}
			}
			partition.selectionSummary.IncludedRecords = partition.selectionSummary.InputRecords
		} else {
			partition.eligibleRecords = nil
			partition.selectionSummary = RecordSelectionSummary{}
		}
		partition.Evaluation = EvaluationSet{Selection: policy.Selection, Seed: parameters.EvaluationSeed(), SHA256: emptyEvaluationDigest()}
		return partition, nil
	}
	if !evaluationDisabled && IsIndexedEvaluationSelection(policy.Selection) {
		return newIndexedRecordPartition(ctx, partition, policy, codec, objective, conversation)
	}
	var candidates evaluationHeap
	heap.Init(&candidates)
	groupCandidates := map[string]*evaluationHeap{}
	var records, completedBytes, totalBytes int64
	for _, input := range ordered {
		totalBytes += input.Bytes
	}
	workers := min(runtime.NumCPU(), len(ordered), 32)
	scanContext, cancelScans := context.WithCancel(ctx)
	defer cancelScans()
	jobs := make(chan int)
	results := make(chan evaluationScanResult, workers)
	var scans sync.WaitGroup
	scans.Add(workers)
	for range workers {
		go func() {
			defer scans.Done()
			for inputPosition := range jobs {
				result := scanEvaluationInput(scanContext, ordered[inputPosition], inputPosition, parameters.EvaluationSeed(), policy, evaluationDisabled)
				select {
				case results <- result:
				case <-scanContext.Done():
					return
				}
				if result.err != nil {
					return
				}
			}
		}()
	}
	go func() {
		defer close(jobs)
		for inputPosition := range ordered {
			select {
			case jobs <- inputPosition:
			case <-scanContext.Done():
				return
			}
		}
	}()
	go func() {
		scans.Wait()
		close(results)
	}()
	completedShards := 0
	for result := range results {
		if result.err != nil {
			cancelScans()
			return RecordPartition{}, result.err
		}
		input := ordered[result.inputPosition]
		records += result.records
		partition.selectionSummary.IncludedRecords += result.records
		partition.selectionSummary.SkippedRecords += result.skippedRecords
		mergeRecordCounts(&partition.selectionSummary.IncludedLicenses, result.includedLicenses)
		mergeRecordCounts(&partition.selectionSummary.SkippedLicenses, result.skippedLicenses)
		if input.Corpus != "" {
			partition.eligibleRecords[input.Corpus] += result.records
		}
		for _, candidate := range result.candidates {
			candidateHeap := &candidates
			if policy.Selection == "stratified-lowest-sha256-v1" {
				candidateHeap = groupCandidates[candidate.corpus]
				if candidateHeap == nil {
					candidateHeap = &evaluationHeap{}
					heap.Init(candidateHeap)
					groupCandidates[candidate.corpus] = candidateHeap
				}
			}
			pushEvaluationCandidate(candidateHeap, candidate, policy.MaxRecords)
		}
		completedShards++
		completedBytes += input.Bytes
		if progress != nil {
			progress(PartitionProgress{CurrentShard: completedShards, TotalShards: len(ordered), Workers: workers, Records: records, Bytes: completedBytes, TotalBytes: totalBytes})
		}
	}
	if err := ctx.Err(); err != nil {
		return RecordPartition{}, err
	}
	if records == 0 {
		return RecordPartition{}, fmt.Errorf("record filters select no training records")
	}
	if evaluationDisabled {
		partition.Evaluation = EvaluationSet{Selection: policy.Selection, Seed: parameters.EvaluationSeed(), SHA256: emptyEvaluationDigest()}
		return partition, nil
	}
	if policy.Selection == "contiguous-tail-v1" {
		if objective != "causal-language-modeling" {
			return RecordPartition{}, fmt.Errorf("contiguous-tail-v1 evaluation requires causal-language-modeling")
		}
		if records != 1 || candidates.Len() != 1 {
			return RecordPartition{}, fmt.Errorf("contiguous-tail-v1 evaluation requires exactly one eligible canonical record; found %d", records)
		}
		candidate := candidates[0]
		var text string
		err := shard.ReadRecordsAt(ordered[candidate.input].Path, []int64{candidate.row}, func(_ int64, view shard.RecordView) error {
			text = view.Text
			return nil
		})
		if err != nil {
			return RecordPartition{}, fmt.Errorf("read contiguous-tail evaluation record: %w", err)
		}
		offset := int64(math.Floor(float64(len(text)) * (1 - policy.Fraction)))
		for offset < int64(len(text)) && offset > 0 && !utf8.RuneStart(text[offset]) {
			offset++
		}
		if offset <= 0 || offset >= int64(len(text)) || !utf8.ValidString(text[:offset]) || !utf8.ValidString(text[offset:]) {
			return RecordPartition{}, fmt.Errorf("contiguous-tail-v1 evaluation cannot split the eligible record at fraction %.6f", policy.Fraction)
		}
		evaluationBytes := int64(len(text)) - offset
		if evaluationBytes > policy.MaxBytes {
			return RecordPartition{}, fmt.Errorf("contiguous-tail-v1 evaluation needs %d bytes, exceeding evaluation_max_bytes=%d", evaluationBytes, policy.MaxBytes)
		}
		partition.evaluationSplits = map[string]int64{candidate.key: offset}
		partition.selected[candidate.key] = true
		partition.selectionSummary.PartiallyHeldOutRecords = 1
		records, tokenTargets, err := readEvaluationRecords(ctx, ordered, []evaluationCandidate{candidate}, partition.evaluationSplits, codec, objective, conversation)
		if err != nil {
			return RecordPartition{}, err
		}
		hasher := sha256.New()
		_, _ = fmt.Fprintf(hasher, "%s:%d\n", candidate.key, offset)
		partition.evaluationRecords = records
		partition.Evaluation = EvaluationSet{
			Selection: policy.Selection, Seed: parameters.EvaluationSeed(), Records: 1,
			TokenTargets: tokenTargets, TextBytes: evaluationBytes, SHA256: hex.EncodeToString(hasher.Sum(nil)),
		}
		return partition, nil
	}
	desired := int(math.Ceil(float64(records) * policy.Fraction))
	if records < 2 {
		desired = 0
	} else {
		desired = min(desired, policy.MaxRecords, int(records-1))
		if desired < 1 {
			desired = 1
		}
	}
	var selected []evaluationCandidate
	var selectedBytes int64
	if policy.Selection == "stratified-lowest-sha256-v1" {
		groups := make([]string, 0, len(groupCandidates))
		values := make(map[string][]evaluationCandidate, len(groupCandidates))
		maxRounds := 0
		for group, candidates := range groupCandidates {
			groups = append(groups, group)
			values[group] = append([]evaluationCandidate(nil), (*candidates)...)
			sort.Slice(values[group], func(i, j int) bool { return bytes.Compare(values[group][i].score[:], values[group][j].score[:]) < 0 })
			maxRounds = max(maxRounds, len(values[group]))
		}
		sizes, err := evaluationCandidateSizes(ctx, ordered, flattenEvaluationCandidates(values))
		if err != nil {
			return RecordPartition{}, err
		}
		for group := range values {
			for index := range values[group] {
				values[group][index].textBytes = sizes[values[group][index].key]
			}
		}
		sort.Strings(groups)
		for round := 0; round < maxRounds && len(selected) < desired; round++ {
			for _, group := range groups {
				if round >= len(values[group]) {
					continue
				}
				candidate := values[group][round]
				if candidate.textBytes > policy.MaxBytes-selectedBytes {
					continue
				}
				selected = append(selected, candidate)
				selectedBytes += candidate.textBytes
				if len(selected) == desired {
					break
				}
			}
		}
	} else {
		values := append([]evaluationCandidate(nil), candidates...)
		sort.Slice(values, func(i, j int) bool { return bytes.Compare(values[i].score[:], values[j].score[:]) < 0 })
		sizes, err := evaluationCandidateSizes(ctx, ordered, values)
		if err != nil {
			return RecordPartition{}, err
		}
		for index := range values {
			values[index].textBytes = sizes[values[index].key]
		}
		for _, candidate := range values {
			if len(selected) == desired {
				break
			}
			if candidate.textBytes > policy.MaxBytes-selectedBytes {
				continue
			}
			selected = append(selected, candidate)
			selectedBytes += candidate.textBytes
		}
	}
	if desired > 0 && len(selected) == 0 {
		return RecordPartition{}, fmt.Errorf("no held-out record fits evaluation_max_bytes=%d; increase the limit or explicitly disable evaluation", policy.MaxBytes)
	}
	evaluationRecords, tokenTargets, err := readEvaluationRecords(ctx, ordered, selected, nil, codec, objective, conversation)
	if err != nil {
		return RecordPartition{}, err
	}
	partition.evaluationRecords = evaluationRecords
	sort.Slice(selected, func(i, j int) bool { return selected[i].key < selected[j].key })
	hasher := sha256.New()
	for _, candidate := range selected {
		partition.selected[candidate.key] = true
		if _, ok := partition.eligibleRecords[candidate.corpus]; ok {
			partition.eligibleRecords[candidate.corpus]--
		}
		_, _ = fmt.Fprintln(hasher, candidate.key)
	}
	partition.Evaluation = EvaluationSet{
		Selection: policy.Selection, Seed: parameters.EvaluationSeed(), Records: int64(len(selected)),
		TokenTargets: tokenTargets, TextBytes: selectedBytes, SHA256: hex.EncodeToString(hasher.Sum(nil)),
	}
	partition.selectionSummary.HeldOutRecords = int64(len(selected))
	return partition, nil
}

// EvaluationSeed is the seed that picks held-out records: the evaluation
// policy's own when set, otherwise the training seed.
func (parameters ResolvedParameters) EvaluationSeed() uint64 {
	if parameters.Evaluation != nil && parameters.Evaluation.Seed != nil {
		return *parameters.Evaluation.Seed
	}
	return parameters.Seed
}

// IsIndexedEvaluationSelection reports whether a policy selects held-out rows
// with bounded direct Parquet reads instead of enumerating the corpus.
func IsIndexedEvaluationSelection(selection string) bool {
	return selection == "indexed-sample-v1" || selection == "stratified-indexed-sample-v1"
}

type indexedInputGroup struct {
	name    string
	inputs  []int
	records int64
}

type indexedCandidate struct {
	evaluationCandidate
	order  int
	record Record
}

func newIndexedRecordPartition(ctx context.Context, partition RecordPartition, policy *EvaluationPolicy, codec TokenCodec, objective string, conversation ConversationTransform) (RecordPartition, error) {
	var totalRecords int64
	groupsByName := map[string]*indexedInputGroup{}
	for inputPosition, input := range partition.inputs {
		if input.Records <= 0 || totalRecords > math.MaxInt64-input.Records {
			return RecordPartition{}, fmt.Errorf("select indexed evaluation rows from shard %s: declared record count is invalid", input.SHA256)
		}
		totalRecords += input.Records
		name := ""
		if policy.Selection == "stratified-indexed-sample-v1" {
			name = input.Corpus
			if name == "" {
				return RecordPartition{}, fmt.Errorf("stratified indexed evaluation requires corpus identity for shard %s", input.SHA256)
			}
		}
		group := groupsByName[name]
		if group == nil {
			group = &indexedInputGroup{name: name}
			groupsByName[name] = group
		}
		group.inputs = append(group.inputs, inputPosition)
		group.records += input.Records
	}
	if totalRecords < 2 {
		partition.eligibleRecords = nil
		partition.selectionSummary = RecordSelectionSummary{}
		partition.Evaluation = EvaluationSet{Selection: policy.Selection, Seed: partition.parameters.EvaluationSeed(), SHA256: emptyEvaluationDigest()}
		return partition, nil
	}
	desired := desiredEvaluationRecords(totalRecords, policy.Fraction, policy.MaxRecords)
	if desired < 1 {
		return RecordPartition{}, fmt.Errorf("indexed evaluation policy selects no held-out records")
	}
	groups := make([]*indexedInputGroup, 0, len(groupsByName))
	for _, group := range groupsByName {
		groups = append(groups, group)
	}
	sort.Slice(groups, func(i, j int) bool { return groups[i].name < groups[j].name })
	perGroupTarget := (desired + len(groups) - 1) / len(groups)
	candidateGroups := make([][]evaluationCandidate, len(groups))
	maxRounds := 0
	for groupPosition, group := range groups {
		probeLimit := int64(max(1024, perGroupTarget*16))
		probeLimit = min(probeLimit, group.records)
		candidateGroups[groupPosition] = indexedEvaluationCandidates(partition.inputs, *group, partition.parameters.EvaluationSeed(), int(probeLimit))
		maxRounds = max(maxRounds, len(candidateGroups[groupPosition]))
	}
	var candidates []indexedCandidate
	for round := 0; round < maxRounds; round++ {
		for groupPosition := range candidateGroups {
			if round >= len(candidateGroups[groupPosition]) {
				continue
			}
			candidate := candidateGroups[groupPosition][round]
			candidates = append(candidates, indexedCandidate{evaluationCandidate: candidate, order: len(candidates)})
		}
	}
	byInput := make(map[int][]int)
	for index, candidate := range candidates {
		byInput[candidate.input] = append(byInput[candidate.input], index)
	}
	for inputPosition, indexes := range byInput {
		sort.Slice(indexes, func(i, j int) bool { return candidates[indexes[i]].row < candidates[indexes[j]].row })
		positions := make([]int64, len(indexes))
		byRow := make(map[int64]int, len(indexes))
		for position, candidateIndex := range indexes {
			row := candidates[candidateIndex].row
			positions[position] = row
			byRow[row] = candidateIndex
		}
		input := partition.inputs[inputPosition]
		if err := shard.ReadRecordsAt(input.Path, positions, func(row int64, view shard.RecordView) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !inputAllows(input, view) {
				return nil
			}
			candidateIndex, ok := byRow[row]
			if !ok {
				return fmt.Errorf("indexed evaluation returned unexpected row %d", row)
			}
			candidates[candidateIndex].record = recordFromView(input, row, view)
			candidates[candidateIndex].textBytes = int64(len(view.Text))
			return nil
		}); err != nil {
			return RecordPartition{}, fmt.Errorf("read indexed evaluation rows from shard %s: %w", input.SHA256, err)
		}
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].order < candidates[j].order })
	selected := make([]indexedCandidate, 0, desired)
	var selectedBytes int64
	for _, candidate := range candidates {
		if len(selected) == desired {
			break
		}
		if candidate.record.SelectionID == "" || candidate.textBytes > policy.MaxBytes-selectedBytes {
			continue
		}
		selected = append(selected, candidate)
		selectedBytes += candidate.textBytes
	}
	if len(selected) == 0 {
		return RecordPartition{}, fmt.Errorf("bounded indexed evaluation probes found no eligible record fitting evaluation_max_bytes=%d; increase the limit, disable evaluation, or audit the stage filters", policy.MaxBytes)
	}
	sort.Slice(selected, func(i, j int) bool { return selected[i].key < selected[j].key })
	hasher := sha256.New()
	partition.evaluationRecords = make([]Record, 0, len(selected))
	var tokenTargets int64
	for _, candidate := range selected {
		partition.selected[candidate.key] = true
		partition.evaluationRecords = append(partition.evaluationRecords, candidate.record)
		_, _ = fmt.Fprintln(hasher, candidate.key)
		if candidate.record.Conversation == nil && objective == "causal-language-modeling" {
			tokenTargets += int64(codec.Count(candidate.record.Text))
			continue
		}
		_, mask, err := tokenizeRecord(candidate.record, codec, objective, conversation)
		if err != nil {
			return RecordPartition{}, err
		}
		for _, supervised := range mask[1:] {
			if supervised {
				tokenTargets++
			}
		}
	}
	partition.eligibleRecords = nil
	partition.selectionSummary = RecordSelectionSummary{}
	partition.Evaluation = EvaluationSet{
		Selection: policy.Selection, Seed: partition.parameters.EvaluationSeed(), Records: int64(len(selected)),
		TokenTargets: tokenTargets, TextBytes: selectedBytes, SHA256: hex.EncodeToString(hasher.Sum(nil)),
	}
	return partition, nil
}

func desiredEvaluationRecords(total int64, fraction float64, maximum int) int {
	if total < 2 || maximum < 1 || fraction <= 0 {
		return 0
	}
	if float64(total)*fraction >= float64(maximum) {
		return min(maximum, int(total-1))
	}
	desired := int(math.Ceil(float64(total) * fraction))
	return min(max(1, desired), maximum, int(total-1))
}

func indexedEvaluationCandidates(inputs []Input, group indexedInputGroup, seed uint64, limit int) []evaluationCandidate {
	if limit <= 0 || group.records <= 0 {
		return nil
	}
	digest := evaluationScore(seed, "indexed-sample-v1:"+group.name)
	start := int64(binary.BigEndian.Uint64(digest[:8]) % uint64(group.records))
	step := int64(1)
	if group.records > 1 {
		step = int64(binary.BigEndian.Uint64(digest[8:16])%uint64(group.records-1)) + 1
		for greatestCommonDivisor(step, group.records) != 1 {
			step++
			if step >= group.records {
				step = 1
			}
		}
	}
	result := make([]evaluationCandidate, 0, limit)
	ordinal := start
	for range limit {
		remaining := ordinal
		for _, inputPosition := range group.inputs {
			input := inputs[inputPosition]
			if remaining < input.Records {
				result = append(result, evaluationCandidate{key: selectionID(input.SHA256, remaining), corpus: input.Corpus, input: inputPosition, row: remaining})
				break
			}
			remaining -= input.Records
		}
		ordinal = (ordinal + step) % group.records
	}
	return result
}

func greatestCommonDivisor(left, right int64) int64 {
	for right != 0 {
		left, right = right, left%right
	}
	return left
}

func scanEvaluationInput(ctx context.Context, input Input, inputPosition int, seed uint64, policy *EvaluationPolicy, evaluationDisabled bool) evaluationScanResult {
	result := evaluationScanResult{inputPosition: inputPosition}
	if input.Records <= 0 {
		result.err = fmt.Errorf("select evaluation records from shard %s: declared record count must be positive", input.SHA256)
		return result
	}
	physicalRecords, err := shard.RecordCount(input.Path)
	if err != nil {
		result.err = fmt.Errorf("read evaluation row count from shard %s: %w", input.SHA256, err)
		return result
	}
	if physicalRecords != input.Records {
		result.err = fmt.Errorf("shard %s contains %d records, corpus BOM declares %d", input.SHA256, physicalRecords, input.Records)
		return result
	}
	var candidates evaluationHeap
	heap.Init(&candidates)
	addCandidate := func(row int64, license string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		result.records++
		if license != "" {
			if result.includedLicenses == nil {
				result.includedLicenses = map[string]int64{}
			}
			result.includedLicenses[license]++
		}
		if evaluationDisabled {
			return nil
		}
		key := selectionID(input.SHA256, row)
		candidate := evaluationCandidate{key: key, corpus: input.Corpus, score: evaluationScore(seed, key), input: inputPosition, row: row}
		pushEvaluationCandidate(&candidates, candidate, policy.MaxRecords)
		return nil
	}
	if input.RecordFilter == nil {
		for row := int64(0); row < input.Records; row++ {
			if err := addCandidate(row, ""); err != nil {
				result.err = err
				return result
			}
		}
	} else if err := shard.WalkRecords(input.Path, func(row int64, view shard.RecordView) error {
		if !inputAllows(input, view) {
			result.skippedRecords++
			if result.skippedLicenses == nil {
				result.skippedLicenses = map[string]int64{}
			}
			result.skippedLicenses[selectionLicense(view.License)]++
			return nil
		}
		return addCandidate(row, selectionLicense(view.License))
	}); err != nil {
		result.err = fmt.Errorf("apply record filters to shard %s: %w", input.SHA256, err)
		return result
	}
	result.candidates = append(result.candidates, candidates...)
	return result
}

func pushEvaluationCandidate(values *evaluationHeap, candidate evaluationCandidate, limit int) {
	if values.Len() < limit {
		heap.Push(values, candidate)
	} else if bytes.Compare(candidate.score[:], (*values)[0].score[:]) < 0 {
		heap.Pop(values)
		heap.Push(values, candidate)
	}
}

func mergeRecordCounts(target *map[string]int64, source map[string]int64) {
	if len(source) == 0 {
		return
	}
	if *target == nil {
		*target = map[string]int64{}
	}
	for key, value := range source {
		(*target)[key] += value
	}
}

func selectionLicense(value string) string {
	if strings.TrimSpace(value) == "" {
		return "(unset)"
	}
	return value
}

func flattenEvaluationCandidates(groups map[string][]evaluationCandidate) []evaluationCandidate {
	var flattened []evaluationCandidate
	for _, values := range groups {
		flattened = append(flattened, values...)
	}
	return flattened
}

func evaluationCandidateSizes(ctx context.Context, inputs []Input, candidates []evaluationCandidate) (map[string]int64, error) {
	grouped := make(map[int][]evaluationCandidate)
	for _, candidate := range candidates {
		grouped[candidate.input] = append(grouped[candidate.input], candidate)
	}
	sizes := make(map[string]int64, len(candidates))
	for inputPosition := range inputs {
		values := grouped[inputPosition]
		if len(values) == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		sort.Slice(values, func(i, j int) bool { return values[i].row < values[j].row })
		positions := make([]int64, len(values))
		for index, candidate := range values {
			positions[index] = candidate.row
		}
		valuesByPosition, err := shard.ReadRecordTextSizes(inputs[inputPosition].Path, positions)
		if err != nil {
			return nil, fmt.Errorf("read evaluation candidate sizes from shard %s: %w", inputs[inputPosition].SHA256, err)
		}
		for index, candidate := range values {
			sizes[candidate.key] = valuesByPosition[index]
		}
	}
	return sizes, nil
}

func readEvaluationRecords(ctx context.Context, inputs []Input, selected []evaluationCandidate, splitOffsets map[string]int64, codec TokenCodec, objective string, conversation ConversationTransform) ([]Record, int64, error) {
	grouped := make(map[int][]evaluationCandidate)
	for _, candidate := range selected {
		grouped[candidate.input] = append(grouped[candidate.input], candidate)
	}
	records := make([]Record, 0, len(selected))
	var tokenTargets int64
	for inputPosition, input := range inputs {
		values := grouped[inputPosition]
		if len(values) == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		sort.Slice(values, func(i, j int) bool { return values[i].row < values[j].row })
		positions := make([]int64, len(values))
		for index, candidate := range values {
			positions[index] = candidate.row
		}
		err := shard.ReadRecordsAt(input.Path, positions, func(row int64, view shard.RecordView) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			record := recordFromView(input, row, view)
			if offset, ok := splitOffsets[record.SelectionID]; ok {
				if offset <= 0 || offset >= int64(len(record.Text)) || !utf8.ValidString(record.Text[:offset]) || !utf8.ValidString(record.Text[offset:]) {
					return fmt.Errorf("evaluation split for %s is outside a UTF-8 record boundary", record.SelectionID)
				}
				record.Text = record.Text[offset:]
			}
			if record.Conversation == nil && objective == "causal-language-modeling" {
				tokenTargets += int64(codec.Count(record.Text))
				records = append(records, record)
				return nil
			}
			_, mask, err := tokenizeRecord(record, codec, objective, conversation)
			if err != nil {
				return err
			}
			for _, supervised := range mask[1:] {
				if supervised {
					tokenTargets++
				}
			}
			records = append(records, record)
			return nil
		})
		if err != nil {
			return nil, 0, fmt.Errorf("read selected evaluation records from shard %s: %w", input.SHA256, err)
		}
	}
	return records, tokenTargets, nil
}

func (partition RecordPartition) TrainingRecords() (RecordSource, error) {
	source, err := NewCanonicalRecordSourceWithTokenizer(partition.inputs, partition.parameters, partition.codec)
	if err != nil {
		return nil, err
	}
	return partitionedRecordSource{source: source, partition: partition}, nil
}

// TrainingMeasurementRecords streams each eligible non-evaluation record once
// in immutable shard order. It deliberately skips training shuffle and corpus
// balancing so corpus/tokenizer preflight can measure the unique source without
// allocating the configured shuffle buffer or replaying epochs.
func (partition RecordPartition) TrainingMeasurementRecords() RecordSource {
	return partitionedRecordSource{source: rawRecordSource{inputs: partition.inputs}, partition: partition}
}

func (partition RecordPartition) EvaluationRecords() RecordSource {
	return sliceRecordSource(partition.evaluationRecords)
}

func (partition RecordPartition) TrainingByteTargets(ctx context.Context) (int64, error) {
	var perEpoch int64
	err := rawRecordSource{inputs: partition.inputs}.Stream(ctx, func(record Record) error {
		record, keep, err := partition.trainingRecord(record)
		if err != nil {
			return err
		}
		if !keep {
			return nil
		}
		_, mask, err := tokenizeRecord(record, partition.codec, partition.objective, partition.conversation)
		if err != nil {
			return err
		}
		// Records and epochs share one stream. Only its first token lacks
		// a predecessor, so subtract it once after counting all epochs.
		value := int64(0)
		for _, supervised := range mask {
			if supervised {
				value++
			}
		}
		if perEpoch > math.MaxInt64-value {
			return fmt.Errorf("training byte-token target count overflows int64")
		}
		perEpoch += value
		return nil
	})
	if err != nil {
		return 0, err
	}
	if perEpoch < 2 || perEpoch > math.MaxInt64/partition.parameters.Epochs {
		return 0, fmt.Errorf("held-out partition leaves no usable training targets")
	}
	total := perEpoch * partition.parameters.Epochs
	if partition.objective != "assistant-response-modeling" {
		total--
	}
	return total, nil
}

// TrainingStepCapacity verifies that the finite epoch stream can supply the
// requested optimizer steps. It stops as soon as the request is satisfiable;
// an exhausted stream returns its exact smaller capacity.
func (partition RecordPartition) TrainingStepCapacity(ctx context.Context, requested int64) (int64, bool, error) {
	return partition.trainingStepCapacityWithProgress(ctx, requested, nil)
}

func (partition RecordPartition) trainingStepCapacityWithProgress(ctx context.Context, requested int64, progress func(records, sequences int64)) (int64, bool, error) {
	if requested <= 0 || partition.parameters.BatchSize <= 0 || partition.parameters.SequenceLength <= 0 {
		return 0, false, fmt.Errorf("requested steps, batch size, and sequence length must be positive")
	}
	requiredSequences, overflow := multiplyInt64(requested, partition.parameters.BatchSize)
	if overflow {
		return 0, false, fmt.Errorf("requested training sequence count overflows int64")
	}
	sequences, sufficient, err := partition.trainingSequenceCapacityWithProgress(ctx, requiredSequences, progress)
	if err != nil {
		return 0, false, err
	}
	if sufficient {
		return requested, true, nil
	}
	steps := sequences / partition.parameters.BatchSize
	if sequences%partition.parameters.BatchSize != 0 {
		steps++
	}
	return steps, steps >= requested, nil
}

// WithMinimumEpochsForSteps returns the smallest deterministic pass count that
// can supply the requested optimizer steps. Token-budget stages use this during
// preflight so a finite corpus cannot run out after accelerators have started.
func (partition RecordPartition) WithMinimumEpochsForSteps(ctx context.Context, requested int64) (RecordPartition, int64, error) {
	return partition.WithMinimumEpochsForStepsProgress(ctx, requested, nil)
}

// WithMinimumEpochsForStepsProgress is WithMinimumEpochsForSteps with bounded
// scan progress suitable for user-facing preflight status.
func (partition RecordPartition) WithMinimumEpochsForStepsProgress(ctx context.Context, requested int64, progress func(CapacityProgress)) (RecordPartition, int64, error) {
	if requested <= 0 || partition.parameters.BatchSize <= 0 || partition.parameters.SequenceLength <= 0 {
		return RecordPartition{}, 0, fmt.Errorf("requested steps, batch size, and sequence length must be positive")
	}
	requiredSequences, overflow := multiplyInt64(requested, partition.parameters.BatchSize)
	if overflow {
		return RecordPartition{}, 0, fmt.Errorf("requested training sequence count overflows int64")
	}
	source, err := partition.capacityEpochSource()
	if err != nil {
		return RecordPartition{}, 0, err
	}
	epochs, err := minimumEpochsForSequences(ctx, source, partition.codec, partition.objective, partition.conversation, int(partition.parameters.SequenceLength), requested, requiredSequences, progress)
	if err != nil {
		return RecordPartition{}, 0, err
	}
	partition.parameters.Epochs = epochs
	return partition, epochs, nil
}

func minimumEpochsForSequences(ctx context.Context, source epochRecordSource, codec TokenCodec, objective string, conversation ConversationTransform, sequenceLength int, requested, requiredSequences int64, progress func(CapacityProgress)) (int64, error) {
	const maximumEpochs = int64(1_000_000)
	packer := sequenceCapacityPacker{sequenceLength: sequenceLength}
	var records, reportedSequences int64
	report := func(event CapacityProgress) {
		if progress != nil {
			if event.Sequences < reportedSequences {
				event.Sequences = reportedSequences
			} else {
				reportedSequences = event.Sequences
			}
			progress(event)
		}
	}
	reached := errors.New("requested training step capacity reached")
	for epoch := int64(0); epoch < maximumEpochs; epoch++ {
		currentPass := epoch + 1
		report(CapacityProgress{CurrentPass: currentPass, CompletedPasses: epoch, Records: records, Sequences: packer.sequences, RequiredSequences: requiredSequences})
		var epochTargets bool
		err := source.streamEpoch(ctx, epoch, func(record Record) error {
			records++
			hasTargets, capacityReached, err := addRecordCapacity(&packer, record, codec, objective, conversation, requiredSequences)
			if err != nil {
				return err
			}
			epochTargets = epochTargets || hasTargets
			if capacityReached {
				return reached
			}
			if records == 1 || records%10_000 == 0 {
				report(CapacityProgress{CurrentPass: currentPass, CompletedPasses: epoch, Records: records, Sequences: packer.sequences, RequiredSequences: requiredSequences})
			}
			return nil
		})
		if errors.Is(err, reached) {
			report(CapacityProgress{CurrentPass: currentPass, CompletedPasses: epoch, Records: records, Sequences: requiredSequences, RequiredSequences: requiredSequences, Complete: true, Sufficient: true})
			return currentPass, nil
		}
		if err != nil {
			return 0, err
		}
		if !epochTargets {
			return 0, fmt.Errorf("training stream contains no usable optimizer steps")
		}
		testedSequences := packer.terminalSequences()
		if testedSequences >= requiredSequences {
			report(CapacityProgress{CurrentPass: currentPass, CompletedPasses: currentPass, Records: records, Sequences: requiredSequences, RequiredSequences: requiredSequences, PassComplete: true, Complete: true, Sufficient: true})
			return currentPass, nil
		}
		report(CapacityProgress{CurrentPass: currentPass, CompletedPasses: currentPass, Records: records, Sequences: testedSequences, RequiredSequences: requiredSequences, PassComplete: true})
	}
	return 0, fmt.Errorf("training stream cannot supply %d optimizer steps within %d epochs", requested, maximumEpochs)
}

type epochRecordSource interface {
	streamEpoch(context.Context, int64, func(Record) error) error
}

type partitionedEpochRecordSource struct {
	source    epochRecordSource
	partition RecordPartition
}

func (source partitionedEpochRecordSource) streamEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	return source.source.streamEpoch(ctx, epoch, func(record Record) error {
		record, keep, err := source.partition.trainingRecord(record)
		if err != nil || !keep {
			return err
		}
		return consume(record)
	})
}

func (partition RecordPartition) capacityEpochSource() (epochRecordSource, error) {
	value, err := NewCanonicalRecordSourceWithTokenizer(partition.inputs, partition.parameters, partition.codec)
	if err != nil {
		return nil, err
	}
	source, ok := value.(*canonicalRecordSource)
	if !ok {
		return nil, fmt.Errorf("canonical record source does not support incremental epoch scans")
	}
	return partitionedEpochRecordSource{source: source, partition: partition}, nil
}

// TrainingSteps scans the finite epoch stream and returns its exact optimizer
// step count after continuous packing and partial-batch flushing.
func (partition RecordPartition) TrainingSteps(ctx context.Context) (int64, error) {
	sequences, _, err := partition.trainingSequenceCapacity(ctx, 0)
	if err != nil {
		return 0, err
	}
	steps := sequences / partition.parameters.BatchSize
	if sequences%partition.parameters.BatchSize != 0 {
		steps++
	}
	if steps <= 0 {
		return 0, fmt.Errorf("held-out partition leaves no usable training steps")
	}
	return steps, nil
}

func (partition RecordPartition) trainingSequenceCapacity(ctx context.Context, requiredSequences int64) (int64, bool, error) {
	return partition.trainingSequenceCapacityWithProgress(ctx, requiredSequences, nil)
}

func (partition RecordPartition) trainingSequenceCapacityWithProgress(ctx context.Context, requiredSequences int64, progress func(records, sequences int64)) (int64, bool, error) {
	bounded := partition
	bounded.parameters.Data.RepeatUntilSteps = false
	source, err := bounded.TrainingRecords()
	if err != nil {
		return 0, false, err
	}
	packer := sequenceCapacityPacker{sequenceLength: int(partition.parameters.SequenceLength)}
	var records int64
	reached := errors.New("requested training step capacity reached")
	err = source.Stream(ctx, func(record Record) error {
		records++
		_, reachedCapacity, err := addRecordCapacity(&packer, record, partition.codec, partition.objective, partition.conversation, requiredSequences)
		if err != nil {
			return err
		}
		if reachedCapacity {
			return reached
		}
		if progress != nil && (records == 1 || records%10_000 == 0) {
			progress(records, packer.sequences)
		}
		return nil
	})
	if errors.Is(err, reached) {
		if progress != nil {
			progress(records, packer.sequences)
		}
		return packer.sequences, true, nil
	}
	if err != nil {
		return 0, false, err
	}
	sequences := packer.terminalSequences()
	if progress != nil {
		progress(records, sequences)
	}
	return sequences, requiredSequences > 0 && sequences >= requiredSequences, nil
}

type sequenceCapacityPacker struct {
	sequenceLength int
	buffered       int
	masks          []bool
	sequences      int64
}

// addRecordCapacity avoids materializing token IDs and all-true loss masks for
// ordinary causal text. Capacity planning needs only the encoded length in
// that case; conversations and masked objectives retain exact tokenization.
func addRecordCapacity(packer *sequenceCapacityPacker, record Record, codec TokenCodec, objective string, conversation ConversationTransform, requiredSequences int64) (bool, bool, error) {
	if record.decodeErr != nil {
		return false, false, record.decodeErr
	}
	if record.Conversation == nil && objective == "causal-language-modeling" {
		tokenCount := record.tokenCount
		if !record.tokensCounted {
			tokenCount = codec.Count(record.Text)
		}
		return true, packer.addFullySupervised(tokenCount, requiredSequences), nil
	}
	tokens, mask, err := tokenizeRecord(record, codec, objective, conversation)
	if err != nil {
		return false, false, err
	}
	hasTargets := slices.Contains(mask, true)
	return hasTargets, packer.add(tokens, mask, requiredSequences), nil
}

// add preserves the worker's continuous-EOS packing window. It reports
// whether at least one supervised sequence was completed by this record.
func (packer *sequenceCapacityPacker) add(tokens []int, mask []bool, requiredSequences int64) bool {
	if !slices.Contains(mask, false) {
		return packer.addFullySupervised(len(tokens), requiredSequences)
	}
	if len(packer.masks) == 0 && packer.buffered > 0 {
		packer.masks = make([]bool, packer.buffered)
		for index := range packer.masks {
			packer.masks[index] = true
		}
	}
	packer.buffered += len(tokens) + 1 // Worker framing appends EOS.
	packer.masks = append(packer.masks, mask...)
	window := packer.sequenceLength + 1
	for packer.buffered >= window {
		if slices.Contains(packer.masks[1:window], true) {
			packer.sequences++
			if requiredSequences > 0 && packer.sequences >= requiredSequences {
				return true
			}
		}
		packer.buffered -= packer.sequenceLength
		packer.masks = packer.masks[packer.sequenceLength:]
	}
	return false
}

func (packer *sequenceCapacityPacker) addFullySupervised(tokenCount int, requiredSequences int64) bool {
	framed := tokenCount + 1 // Worker framing appends EOS.
	if len(packer.masks) > 0 {
		packer.buffered += framed
		for range framed {
			packer.masks = append(packer.masks, true)
		}
		window := packer.sequenceLength + 1
		for packer.buffered >= window {
			packer.sequences++
			if requiredSequences > 0 && packer.sequences >= requiredSequences {
				return true
			}
			packer.buffered -= packer.sequenceLength
			packer.masks = packer.masks[packer.sequenceLength:]
		}
		return false
	}
	packer.buffered += framed
	window := packer.sequenceLength + 1
	if packer.buffered < window {
		return false
	}
	completed := int64((packer.buffered-window)/packer.sequenceLength + 1)
	if requiredSequences > 0 && packer.sequences+completed >= requiredSequences {
		needed := requiredSequences - packer.sequences
		packer.sequences = requiredSequences
		packer.buffered -= int(needed) * packer.sequenceLength
		return true
	}
	packer.sequences += completed
	packer.buffered -= int(completed) * packer.sequenceLength
	return false
}

func (packer *sequenceCapacityPacker) terminalSequences() int64 {
	sequences := packer.sequences
	if packer.buffered > 1 && (len(packer.masks) == 0 || slices.Contains(packer.masks[1:], true)) {
		sequences++
	}
	return sequences
}

type partitionedRecordSource struct {
	source    RecordSource
	partition RecordPartition
}

type sliceRecordSource []Record

func (source sliceRecordSource) Stream(ctx context.Context, consume func(Record) error) error {
	for _, record := range source {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := consume(record); err != nil {
			return err
		}
	}
	return nil
}

func (source partitionedRecordSource) Stream(ctx context.Context, consume func(Record) error) error {
	return source.source.Stream(ctx, func(record Record) error {
		record, keep, err := source.partition.trainingRecord(record)
		if err != nil || !keep {
			return err
		}
		return consume(record)
	})
}

func (source partitionedRecordSource) streamEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	canonical, ok := source.source.(*canonicalRecordSource)
	if !ok {
		return fmt.Errorf("partitioned record source does not expose canonical epochs")
	}
	return canonical.streamEpoch(ctx, epoch, func(record Record) error {
		record, keep, err := source.partition.trainingRecord(record)
		if err != nil || !keep {
			return err
		}
		return consume(record)
	})
}

func (partition RecordPartition) trainingRecord(record Record) (Record, bool, error) {
	if offset, ok := partition.evaluationSplits[record.SelectionID]; ok {
		if record.Conversation != nil {
			return Record{}, false, fmt.Errorf("contiguous evaluation split cannot partition a conversation record")
		}
		if offset <= 0 || offset >= int64(len(record.Text)) || !utf8.ValidString(record.Text[:offset]) {
			return Record{}, false, fmt.Errorf("training split for %s is outside a UTF-8 record boundary", record.SelectionID)
		}
		record.Text = record.Text[:offset]
		return record, true, nil
	}
	return record, !partition.selected[record.SelectionID], nil
}

type rawRecordSource struct {
	inputs  []Input
	include func(Record) bool
}

func (source rawRecordSource) Stream(ctx context.Context, consume func(Record) error) error {
	for _, input := range source.inputs {
		err := shard.WalkRecords(input.Path, func(row int64, view shard.RecordView) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !inputAllows(input, view) {
				return nil
			}
			record := recordFromView(input, row, view)
			if source.include != nil && !source.include(record) {
				return nil
			}
			return consume(record)
		})
		if err != nil {
			return fmt.Errorf("stream canonical shard %s: %w", input.SHA256, err)
		}
	}
	return nil
}

func selectionID(shardHash string, row int64) string { return fmt.Sprintf("%s:%d", shardHash, row) }

func evaluationScore(seed uint64, key string) [32]byte {
	value := make([]byte, 8+len(key))
	binary.BigEndian.PutUint64(value, seed)
	copy(value[8:], key)
	return sha256.Sum256(value)
}

func emptyEvaluationDigest() string {
	digest := sha256.Sum256(nil)
	return hex.EncodeToString(digest[:])
}

type RecordSource interface {
	Stream(context.Context, func(Record) error) error
}

// CountByteTargets returns the exact number of next-token targets produced by
// continuous-EOS packing with the built-in byte tokenizer. The first token in
// the continuous stream is context rather than a prediction target.
func CountByteTargets(ctx context.Context, inputs []Input) (int64, error) {
	var tokens int64
	for _, input := range inputs {
		err := shard.WalkRecords(input.Path, func(_ int64, view shard.RecordView) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if !inputAllows(input, view) {
				return nil
			}
			recordTokens := int64(len(view.Text)) + 1 // UTF-8 bytes plus EOS.
			if tokens > math.MaxInt64-recordTokens {
				return fmt.Errorf("byte-token target count overflows int64")
			}
			tokens += recordTokens
			return nil
		})
		if err != nil {
			return 0, fmt.Errorf("count byte tokens in shard %s: %w", input.SHA256, err)
		}
	}
	if tokens < 2 {
		return 0, fmt.Errorf("canonical stream contains no byte-token prediction targets")
	}
	return tokens - 1, nil
}

// ByteTargetsForEpochs expands a one-epoch next-token target count while
// preserving continuous packing across epoch boundaries. CountByteTargets
// excludes the stream's first token once, not once per epoch.
func ByteTargetsForEpochs(oneEpochTargets, epochs int64) (int64, error) {
	if oneEpochTargets < 1 || epochs < 1 {
		return 0, fmt.Errorf("byte targets and epochs must be positive")
	}
	tokensPerEpoch := oneEpochTargets + 1
	if tokensPerEpoch <= 0 || tokensPerEpoch > math.MaxInt64/epochs {
		return 0, fmt.Errorf("epoch byte-token target count overflows int64")
	}
	return tokensPerEpoch*epochs - 1, nil
}

type canonicalRecordSource struct {
	inputs      []Input
	seed        uint64
	epochs      int64
	repeat      bool
	buffer      int
	bufferBytes int64
	balanced    bool
	weights     map[string]uint64
	codec       TokenCodec
}

func NewCanonicalRecordSource(inputs []Input, parameters ResolvedParameters) (RecordSource, error) {
	return NewCanonicalRecordSourceWithTokenizer(inputs, parameters, byteCodec{})
}

func NewCanonicalRecordSourceWithTokenizer(inputs []Input, parameters ResolvedParameters, codec TokenCodec) (RecordSource, error) {
	if len(inputs) == 0 {
		return nil, fmt.Errorf("canonical record source requires at least one shard input")
	}
	if parameters.Epochs < 1 {
		return nil, fmt.Errorf("canonical record source requires at least one epoch")
	}
	if codec == nil {
		return nil, fmt.Errorf("canonical record source requires a tokenizer")
	}
	if (parameters.Data.Order != "bounded-shuffle-v1" && parameters.Data.Order != "corpus-balanced-shuffle-v1" && parameters.Data.Order != "corpus-weighted-shuffle-v1") || parameters.Data.ShuffleBufferRecords < 1 || parameters.Data.ShuffleBufferBytes < 1 {
		return nil, fmt.Errorf("unsupported canonical record order %q", parameters.Data.Order)
	}
	ordered := orderedInputs(inputs)
	return &canonicalRecordSource{inputs: ordered, seed: parameters.Seed, epochs: parameters.Epochs, repeat: parameters.Data.RepeatUntilSteps, buffer: parameters.Data.ShuffleBufferRecords, bufferBytes: parameters.Data.ShuffleBufferBytes, balanced: parameters.Data.Order == "corpus-balanced-shuffle-v1" || parameters.Data.Order == "corpus-weighted-shuffle-v1", weights: parameters.Data.CorpusWeights, codec: codec}, nil
}

func orderedInputs(inputs []Input) []Input {
	ordered := append([]Input(nil), inputs...)
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].SHA256 != ordered[j].SHA256 {
			return ordered[i].SHA256 < ordered[j].SHA256
		}
		return ordered[i].Path < ordered[j].Path
	})
	return ordered
}

func (source *canonicalRecordSource) Stream(ctx context.Context, consume func(Record) error) error {
	if consume == nil {
		return fmt.Errorf("record consumer is required")
	}
	for epoch := int64(0); source.repeat || epoch < source.epochs; epoch++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		emitted := int64(0)
		if err := source.streamEpoch(ctx, epoch, func(record Record) error {
			emitted++
			return consume(record)
		}); err != nil {
			return err
		}
		if emitted == 0 {
			return fmt.Errorf("canonical record filters select no training records")
		}
		if epoch == math.MaxInt64 {
			return fmt.Errorf("canonical stream epoch counter overflow")
		}
	}
	return nil
}

func (source *canonicalRecordSource) streamEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	if source.balanced {
		return source.streamBalancedEpoch(ctx, epoch, consume)
	}
	return source.streamInputGroup(ctx, epoch, source.inputs, consume)
}

func (source *canonicalRecordSource) streamInputGroup(ctx context.Context, epoch int64, group []Input, consume func(Record) error) error {
	inputs := append([]Input(nil), group...)
	inputRandom := newSplitMix64(source.seed + uint64(epoch)*0x9e3779b97f4a7c15)
	for index := len(inputs) - 1; index > 0; index-- {
		other := inputRandom.intn(index + 1)
		inputs[index], inputs[other] = inputs[other], inputs[index]
	}
	random := newSplitMix64(source.seed ^ 0x6a09e667f3bcc909 ^ uint64(epoch)*0xbf58476d1ce4e5b9)
	buffer := make([]Record, 0, source.buffer)
	var bufferedBytes int64
	emit := func(record Record) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		return consume(record)
	}
	for _, input := range inputs {
		if err := ctx.Err(); err != nil {
			return err
		}
		err := shard.WalkRecords(input.Path, func(row int64, view shard.RecordView) error {
			if !inputAllows(input, view) {
				return nil
			}
			record := recordFromView(input, row, view)
			recordBytes := recordMemoryBytes(record)
			if recordBytes > source.bufferBytes {
				return emit(record)
			}
			for len(buffer) > 0 && (len(buffer) >= source.buffer || bufferedBytes+recordBytes > source.bufferBytes) {
				position := random.intn(len(buffer))
				selected := buffer[position]
				if err := emit(selected); err != nil {
					return err
				}
				bufferedBytes -= recordMemoryBytes(selected)
				last := len(buffer) - 1
				buffer[position] = buffer[last]
				buffer = buffer[:last]
			}
			buffer = append(buffer, record)
			bufferedBytes += recordBytes
			return nil
		})
		if err != nil {
			return fmt.Errorf("stream canonical shard %s in epoch %d: %w", input.SHA256, epoch+1, err)
		}
	}
	for len(buffer) > 0 {
		position := random.intn(len(buffer))
		if err := emit(buffer[position]); err != nil {
			return err
		}
		last := len(buffer) - 1
		bufferedBytes -= recordMemoryBytes(buffer[position])
		buffer[position] = buffer[last]
		buffer = buffer[:last]
	}
	return nil
}

type balancedRecord struct {
	record Record
	err    error
}

// streamBalancedEpoch chooses the corpus with the fewest emitted tokenizer
// targets. This keeps cumulative training exposure balanced even when record
// lengths differ, while each corpus retains the bounded shuffle contract.
func (source *canonicalRecordSource) streamBalancedEpoch(ctx context.Context, epoch int64, consume func(Record) error) error {
	groups := map[string][]Input{}
	for _, input := range source.inputs {
		if input.Corpus == "" {
			return fmt.Errorf("corpus-balanced record order requires corpus identity for shard %s", input.SHA256)
		}
		groups[input.Corpus] = append(groups[input.Corpus], input)
	}
	names := make([]string, 0, len(groups))
	for name := range groups {
		names = append(names, name)
	}
	sort.Strings(names)
	weights := make([]uint64, len(names))
	for position, name := range names {
		weights[position] = 1
		if len(source.weights) != 0 {
			weights[position] = source.weights[name]
			if weights[position] == 0 {
				return fmt.Errorf("corpus-weighted record order requires a weight for corpus %q", name)
			}
		}
	}
	for name := range source.weights {
		if _, exists := groups[name]; !exists {
			return fmt.Errorf("corpus-weighted record order declares unknown corpus %q", name)
		}
	}
	streamContext, cancel := context.WithCancel(ctx)
	defer cancel()
	streams := make([]<-chan balancedRecord, 0, len(names))
	codecs := make([]TokenCodec, len(names))
	parallelTokenization := true
	for index := range names {
		cloned, err := cloneTokenCodec(source.codec)
		if err != nil {
			parallelTokenization = false
			break
		}
		codecs[index] = cloned
	}
	for position, name := range names {
		output := make(chan balancedRecord)
		streams = append(streams, output)
		group := groups[name]
		go func(groupPosition int, values []Input, destination chan<- balancedRecord) {
			defer close(destination)
			groupSource := *source
			groupSource.seed ^= uint64(groupPosition+1) * 0x9e3779b97f4a7c15
			err := groupSource.streamInputGroup(streamContext, epoch, values, func(record Record) error {
				if parallelTokenization {
					if record.Conversation == nil {
						record.preparedTokens = codecs[groupPosition].Encode(record.Text)
						record.tokenCount = len(record.preparedTokens)
					} else {
						record.tokenCount = codecs[groupPosition].Count(record.Text)
					}
					record.tokensCounted = true
				}
				select {
				case destination <- balancedRecord{record: record}:
					return nil
				case <-streamContext.Done():
					return streamContext.Err()
				}
			})
			if err != nil && streamContext.Err() == nil {
				select {
				case destination <- balancedRecord{err: err}:
				case <-streamContext.Done():
				}
			}
		}(position, group, output)
	}
	// A producer stops and closes its channel when the context ends, so a
	// closed channel then means a truncated corpus, not an exhausted one.
	receive := func(stream <-chan balancedRecord) (balancedRecord, bool, error) {
		select {
		case item, ok := <-stream:
			return item, ok, ctx.Err()
		case <-ctx.Done():
			return balancedRecord{}, false, ctx.Err()
		}
	}
	heads := make([]balancedRecord, len(streams))
	active := make([]bool, len(streams))
	emitted := make([]int64, len(streams))
	activeCount := 0
	for index, stream := range streams {
		item, ok, err := receive(stream)
		if err != nil {
			return err
		}
		if !ok {
			continue
		}
		if item.err != nil {
			return item.err
		}
		heads[index], active[index] = item, true
		activeCount++
	}
	for activeCount > 0 {
		selected := -1
		for index := range streams {
			if active[index] && (selected < 0 || weightedBefore(emitted[index], weights[index], emitted[selected], weights[selected])) {
				selected = index
			}
		}
		record := heads[selected].record
		if !record.tokensCounted {
			record.tokenCount = source.codec.Count(record.Text)
			record.tokensCounted = true
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := consume(record); err != nil {
			return err
		}
		emitted[selected] += int64(record.tokenCount) + 1
		item, ok, err := receive(streams[selected])
		if err != nil {
			return err
		}
		if !ok {
			// A weighted pass ends when its first corpus is exhausted. Draining
			// the remaining corpora would silently change the declared token
			// ratios for the rest of the pass. Token-budget streams begin another
			// deterministic pass when more optimizer steps are needed.
			if len(source.weights) != 0 {
				return nil
			}
			active[selected] = false
			activeCount--
			continue
		}
		if item.err != nil {
			return item.err
		}
		heads[selected] = item
	}
	return nil
}

func weightedBefore(leftTokens int64, leftWeight uint64, rightTokens int64, rightWeight uint64) bool {
	leftHigh, leftLow := bits.Mul64(uint64(leftTokens), rightWeight)
	rightHigh, rightLow := bits.Mul64(uint64(rightTokens), leftWeight)
	if leftHigh != rightHigh {
		return leftHigh < rightHigh
	}
	return leftLow < rightLow
}

func recordFromView(input Input, row int64, view shard.RecordView) Record {
	result := Record{SelectionID: selectionID(input.SHA256, row), ID: view.ID, Text: view.Text, Source: view.Source, License: view.License, Language: view.Language, Corpus: input.Corpus}
	if view.Kind == record.KindConversation {
		conversation, err := record.DecodeConversation(view.Text)
		if err != nil {
			result.decodeErr = fmt.Errorf("decode canonical conversation: %w", err)
		} else {
			result.Conversation = &conversation
		}
	}
	return result
}

func inputsHaveRecordFilters(inputs []Input) bool {
	for _, input := range inputs {
		if input.RecordFilter != nil {
			return true
		}
	}
	return false
}

func inputAllows(input Input, view shard.RecordView) bool {
	return input.RecordFilter == nil || input.RecordFilter.Allows(input.Corpus, view)
}

// recordMemoryBytes accounts for retained string data and the five string
// headers in Record. It is deliberately conservative and keeps the shuffle
// window bounded by bytes as well as record count.
func recordMemoryBytes(record Record) int64 {
	return int64(7*16 + len(record.SelectionID) + len(record.ID) + len(record.Text) + len(record.Source) + len(record.License) + len(record.Language) + len(record.Corpus))
}

// splitMix64 is specified here rather than delegated to math/rand so record
// ordering remains stable across Go runtime revisions.
type splitMix64 struct{ state uint64 }

func newSplitMix64(seed uint64) *splitMix64 { return &splitMix64{state: seed} }

func (random *splitMix64) next() uint64 {
	random.state += 0x9e3779b97f4a7c15
	value := random.state
	value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9
	value = (value ^ (value >> 27)) * 0x94d049bb133111eb
	return value ^ (value >> 31)
}

func (random *splitMix64) intn(limit int) int {
	if limit <= 0 {
		panic("splitMix64.intn called with a non-positive limit")
	}
	return int(random.next() % uint64(limit))
}
