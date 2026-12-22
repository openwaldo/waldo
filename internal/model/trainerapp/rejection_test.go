// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package trainerapp

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/training"
)

// Each protocol violation must be rejected by the check that names it, not by
// a later, unrelated check. Asserting the reason keeps every guard load-bearing.
func TestTrainRejectionReasons(t *testing.T) {
	for mode, want := range map[string]string{
		"after-complete-valid": "frame after complete",
		"protocol-2-valid":     "unsupported trainer protocol 2",
		"event-with-error":     "invalid event frame",
		"checkpoint-regress":   "invalid/nonmonotonic progress",
		"profile":              "inconsistent counters/profile",
		"unknown":              `unknown trainer frame "surprise"`,
	} {
		t.Run(mode, func(t *testing.T) {
			ctx, req := setup(t, mode)
			c, err := Open(ctx, req, nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err = c.Train(ctx, begin(t, c), evals(), source, nil); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}

// A negative training loss is a numerical failure of the trainer, classified
// so the lifecycle does not retry it as a transport problem.
func TestNegativeTrainingLossIsNumericalIntegrity(t *testing.T) {
	ctx, req := setup(t, "negative-loss")
	c, err := Open(ctx, req, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, err = c.Train(ctx, begin(t, c), evals(), source, nil)
	if training.WorkerErrorClass(err) != training.WorkerErrorNumericalIntegrity {
		t.Fatalf("expected numerical-integrity, got %v", err)
	}
	b := Begin{Data: data()}
	loss := -1.0
	if err := validateEvent(Event{Kind: "progress", Step: 1, Tokens: 4, Loss: &loss}, b, 0, 0); training.WorkerErrorClass(err) != training.WorkerErrorNumericalIntegrity {
		t.Fatalf("expected numerical-integrity, got %v", err)
	}
}

// Begin is validated against the launch and the pinned schemas before any
// trainer process starts.
func TestBeginRejectedBeforeLaunch(t *testing.T) {
	for mode, want := range map[string]string{
		"objective":           "unsupported begin objective",
		"scratch":             "begin scratch differs from launch",
		"determinism":         "invalid determinism",
		"steps":               "invalid data budget",
		"vocabulary":          "missing tokenizer facts",
		"architecture-hash":   "architecture/parameter hash mismatch",
		"architecture-schema": "width",
		"parameters-schema":   "lr",
	} {
		t.Run(mode, func(t *testing.T) {
			ctx, req := setup(t, "ok")
			if mode == "architecture-schema" {
				strictArchitecture(t, req)
			}
			c, err := Open(ctx, req, []string{"causal-language-modeling"})
			if err != nil {
				t.Fatal(err)
			}
			b := begin(t, c)
			switch mode {
			case "objective":
				b.Objective = "assistant-response-modeling"
			case "scratch":
				b.Paths.Scratch = t.TempDir()
			case "determinism":
				b.Determinism = "sometimes"
			case "steps":
				b.Data.Steps = 0
			case "vocabulary":
				b.Tokenizer.VocabularySize = 0
			case "architecture-hash":
				b.Architecture = map[string]any{"width": 1}
			case "architecture-schema":
				b.Architecture = map[string]any{"width": "wide"}
				b.ArchitectureSHA256 = digest(b.Architecture)
			case "parameters-schema":
				b.Parameters = map[string]any{"lr": "fast"}
				b.ParametersSHA256 = digest(b.Parameters)
			}
			evidence := len(c.Evidence())
			_, err = c.Train(ctx, b, evals(), source, nil)
			if err == nil || !strings.Contains(err.Error(), want) || len(c.Evidence()) != evidence {
				t.Fatalf("expected %q before launch, got %v", want, err)
			}
		})
	}
}

func strictArchitecture(t *testing.T, req applaunch.Request) {
	t.Helper()
	dir := req.Source.Directory
	if err := os.Chmod(dir, 0755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "architecture.json")
	if err := os.Chmod(path, 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"type":"object","properties":{"width":{"type":"integer"}},"additionalProperties":false}`), 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0555); err != nil {
		t.Fatal(err)
	}
}

func beginWith(t *testing.T, c *Client, d training.ExternalDataParameters) Begin {
	t.Helper()
	b := begin(t, c)
	r, err := c.Resolve(context.Background(), b.Architecture, map[string]any{}, d, single())
	if err != nil {
		t.Fatal(err)
	}
	b.Data, b.Parameters, b.ParametersSHA256, b.Batch = d, r.Parameters, r.ParametersSHA256, r.Batch
	return b
}

func sequence(ordinal int64) training.PreparedSequence {
	return training.PreparedSequence{Ordinal: ordinal, Tokens: []int{1, 2, 3}, LossMask: []bool{true, true}, Consumption: map[string]int64{"books": 2}}
}
func padding(ordinal int64) training.PreparedSequence {
	return training.PreparedSequence{Ordinal: ordinal, Tokens: []int{0, 0, 0}, LossMask: []bool{false, false}}
}

// WALDO owns the token stream: vocabulary bounds, supervision, the exact step
// budget and final-batch padding are enforced by the sender with a specific reason.
func TestSequenceStreamRejectionReasons(t *testing.T) {
	for mode, want := range map[string]string{
		"vocabulary-bound":         "token outside vocabulary",
		"unsupervised":             "sequence has no supervised targets",
		"over-budget":              "exceeds or differs from data plan",
		"early-padding":            "padding before partial final batch",
		"supervised-after-padding": "supervised sequence after final padding",
	} {
		t.Run(mode, func(t *testing.T) {
			ctx, req := setup(t, "ok")
			c, err := Open(ctx, req, nil)
			if err != nil {
				t.Fatal(err)
			}
			b := begin(t, c)
			var records []training.PreparedSequence
			switch mode {
			case "vocabulary-bound":
				r := sequence(0)
				r.Tokens = []int{1, 2, int(b.Tokenizer.VocabularySize)}
				records = []training.PreparedSequence{r, sequence(1)}
			case "unsupervised":
				r := sequence(0)
				r.LossMask, r.Consumption = []bool{false, false}, nil
				records = []training.PreparedSequence{r, sequence(1)}
			case "over-budget":
				records = []training.PreparedSequence{sequence(0), sequence(1), sequence(2)}
			case "early-padding":
				records = []training.PreparedSequence{padding(0), sequence(1)}
			case "supervised-after-padding":
				b = beginWith(t, c, training.ExternalDataParameters{Steps: 1, SequenceLength: 2, GlobalBatchSequences: 4})
				records = []training.PreparedSequence{sequence(0), padding(1), sequence(2), sequence(3)}
			}
			src := func(ctx context.Context, consume func(training.PreparedSequence) error) error {
				for _, r := range records {
					if err := consume(r); err != nil {
						return err
					}
				}
				return nil
			}
			if _, err = c.Train(ctx, b, evals(), src, nil); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}

// Held-out records must match every pin: identity, count, targets and bytes.
func TestEvaluationRecordPins(t *testing.T) {
	record := func(id string) EvaluationRecord {
		return EvaluationRecord{ID: id, Tokens: []int{1, 2}, LossMask: []bool{true}, TextBytes: 1}
	}
	b := Begin{Tokenizer: training.TokenizerSpec{VocabularySize: 10}, EvaluationSet: training.EvaluationSet{Records: 2, TokenTargets: 2, TextBytes: 2}}
	if err := validateEvaluationRecords(b, []EvaluationRecord{record("a"), record("b")}); err != nil {
		t.Fatal(err)
	}
	if err := validateEvaluationRecords(b, []EvaluationRecord{record("a"), record("a")}); err == nil || !strings.Contains(err.Error(), "identity") {
		t.Fatalf("duplicate held-out record accepted: %v", err)
	}
	// Two records with the pinned target and byte totals still differ from a
	// one-record pin.
	b.EvaluationSet.Records = 1
	if err := validateEvaluationRecords(b, []EvaluationRecord{record("a"), record("b")}); err == nil || !strings.Contains(err.Error(), "differ from pins") {
		t.Fatalf("record count ignored: %v", err)
	}
}

func TestEventOrderingAndEvaluationStep(t *testing.T) {
	b := Begin{Data: training.ExternalDataParameters{Steps: 2, SequenceLength: 2, GlobalBatchSequences: 2}, EvaluationSet: training.EvaluationSet{Records: 1, TokenTargets: 2, TextBytes: 2}}
	loss := 1.0
	// Within the token bound for step 1, but behind the observed step 2.
	if err := validateEvent(Event{Kind: "progress", Step: 1, Tokens: 4, Loss: &loss}, b, 2, 4); err == nil || !strings.Contains(err.Error(), "nonmonotonic") {
		t.Fatalf("step regression accepted: %v", err)
	}
	e := Evaluation{Step: 0, Tokens: 4, NLLSum: 2, TargetTokens: 2, TextBytes: 2, Loss: 1, BitsPerByte: 1 / math.Ln2}
	if err := validateEvent(Event{Kind: "evaluation", Step: 1, Tokens: 4, Evaluation: &e}, b, 1, 4); err == nil || !strings.Contains(err.Error(), "invalid evaluation event") {
		t.Fatalf("evaluation for another step accepted: %v", err)
	}
}

func TestCompleteRejectionReasons(t *testing.T) {
	_, artifacts := publishedFixture(t)
	eval := func(step int64, loss float64) Evaluation {
		return Evaluation{Step: step, Tokens: 4 * step, NLLSum: 2 * loss, TargetTokens: 2, TextBytes: 2, Loss: loss, BitsPerByte: 2 * loss / (2 * math.Ln2)}
	}
	valid := func() (Begin, Complete) {
		b := Begin{Data: training.ExternalDataParameters{Steps: 2, SequenceLength: 2, GlobalBatchSequences: 2}, EvaluationSet: training.EvaluationSet{Records: 1, TokenTargets: 2, TextBytes: 2}}
		c := Complete{Steps: 2, ConsumedTokens: 8, Artifacts: artifacts, ArtifactProfile: "safetensors", Consumption: []training.CorpusConsumption{{Corpus: "books", TokenTargets: 5}, {Corpus: "papers", TokenTargets: 3}}, Evaluations: []Evaluation{eval(1, 1), eval(2, 2)}, SelectedCheckpoint: &training.CheckpointSelection{Step: 1, Tokens: 4, Metric: "heldout_loss", Value: 1}, Environment: map[string]any{}}
		return b, c
	}
	b, c := valid()
	if err := validateComplete(c, b, "safetensors", 2, 8); err != nil {
		t.Fatal(err)
	}
	for name, test := range map[string]struct {
		change func(*Begin, *Complete)
		want   string
	}{
		"short":             {func(b *Begin, c *Complete) { b.Data.Steps = 3 }, "inconsistent counters/profile"},
		"profile":           {func(b *Begin, c *Complete) { c.ArtifactProfile = "huggingface" }, "inconsistent counters/profile"},
		"duplicate-corpus":  {func(b *Begin, c *Complete) { c.Consumption[1].Corpus = "books" }, "invalid completion consumption"},
		"consumption-total": {func(b *Begin, c *Complete) { c.Consumption[1].TokenTargets = 2 }, "consumption total mismatch"},
		"worse-selected": {func(b *Begin, c *Complete) {
			c.SelectedCheckpoint = &training.CheckpointSelection{Step: 2, Tokens: 8, Metric: "heldout_loss", Value: 2}
		}, "not best held-out candidate"},
		"no-eval-not-final": {func(b *Begin, c *Complete) {
			b.EvaluationSet, c.Evaluations = training.EvaluationSet{}, []Evaluation{}
			c.SelectedCheckpoint = &training.CheckpointSelection{Step: 1, Tokens: 4}
		}, "select terminal checkpoint"},
	} {
		t.Run(name, func(t *testing.T) {
			b, c := valid()
			test.change(&b, &c)
			if err := validateComplete(c, b, "safetensors", 2, 8); err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("expected %q, got %v", test.want, err)
			}
		})
	}
}

func trainedCheckpoint(t *testing.T) (context.Context, *Client, Begin, CheckpointReference, Complete, map[int64]CheckpointReference) {
	t.Helper()
	ctx, req := setup(t, "ok")
	c, err := Open(ctx, req, nil)
	if err != nil {
		t.Fatal(err)
	}
	b := begin(t, c)
	candidates := map[int64]CheckpointReference{}
	var ref CheckpointReference
	complete, err := c.Train(ctx, b, evals(), source, func(e Event) error {
		if e.DurableCheckpoint != nil {
			ref = *e.DurableCheckpoint
			candidates[e.Step] = ref
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return ctx, c, b, ref, complete, candidates
}

func rewriteManifest(t *testing.T, b Begin, ref CheckpointReference, change func(map[string]any)) CheckpointReference {
	t.Helper()
	path := filepath.Join(b.CheckpointDirectory, ref.Path)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err = json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	change(m)
	if raw, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, raw, 0600); err != nil {
		t.Fatal(err)
	}
	ref.SHA256 = application.Digest(raw)
	return ref
}

// The independently pinned manifest hash cannot authorize a manifest of the
// wrong kind, schema or consumption shape, or a different execution config.
func TestCheckpointManifestRejectionReasons(t *testing.T) {
	for mode, want := range map[string]string{
		"unclean-path":      "invalid checkpoint reference",
		"kind":              "legacy checkpoints cannot resume",
		"schema-1":          "legacy checkpoints cannot resume",
		"zero-consumption":  "invalid checkpoint consumption",
		"execution-profile": "profile",
		// Manifests from before the execution-parameter split was removed
		// carry fields current WALDO no longer pins; they cannot resume.
		"legacy-execution":            `unknown field "execution"`,
		"legacy-execution-parameters": `unknown field "parameters"`,
		"missing-execution-config":    "plus execution config; legacy checkpoints cannot resume",
	} {
		t.Run(mode, func(t *testing.T) {
			_, _, b, ref, _, _ := trainedCheckpoint(t)
			switch mode {
			case "unclean-path":
				ref.Path = "./" + ref.Path
			case "kind":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { m["kind"] = "other-checkpoint" })
			case "schema-1":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { m["schema"] = 1 })
			case "zero-consumption":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { m["consumption"].(map[string]any)["papers"] = 0 })
			case "execution-profile":
				b.ExecutionConfig.Profile = "distributed"
			case "legacy-execution":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { m["execution"] = map[string]any{} })
			case "legacy-execution-parameters":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { m["execution_config"].(map[string]any)["parameters"] = map[string]any{} })
			case "missing-execution-config":
				ref = rewriteManifest(t, b, ref, func(m map[string]any) { delete(m, "execution_config") })
			}
			if _, err := LoadCheckpoint(b, ref); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}

func TestCompletionFileRejectionReasons(t *testing.T) {
	for mode, want := range map[string]string{
		"selection-tokens":     "selected checkpoint token mismatch",
		"changed-observed":     "completion changed or omitted observed evaluation",
		"duplicate-evaluation": "duplicate completion evaluation",
	} {
		t.Run(mode, func(t *testing.T) {
			_, _, b, _, complete, candidates := trainedCheckpoint(t)
			var observed []Evaluation
			switch mode {
			case "selection-tokens":
				complete.SelectedCheckpoint.Tokens--
				complete.ArtifactEvaluation.Tokens--
			case "changed-observed":
				// WALDO saw a worse score than the completion reports.
				e := complete.Evaluations[0]
				e.Loss, e.NLLSum, e.BitsPerByte = 1.5, 3, e.BitsPerByte*1.5
				observed = []Evaluation{e}
			case "duplicate-evaluation":
				complete.Evaluations = append(complete.Evaluations, complete.Evaluations[0])
			}
			if err := verifyCompletionFiles(complete, b, candidates, observed); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}

// Without held-out pins there is no published-artifact score to accept.
func TestArtifactEvaluationRequiresHeldOutPins(t *testing.T) {
	attempt, err := conformanceFactory(t, "conformance")(context.Background(), "no-heldout", false)
	if err != nil {
		t.Fatal(err)
	}
	candidates := map[int64]CheckpointReference{}
	complete, err := attempt.Client.Train(context.Background(), attempt.Begin, nil, attempt.SourceAt(0), func(e Event) error {
		if e.DurableCheckpoint != nil {
			candidates[e.Step] = *e.DurableCheckpoint
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if err = verifyCompletionFiles(complete, attempt.Begin, candidates, nil); err != nil {
		t.Fatal(err)
	}
	complete.ArtifactEvaluation = &Evaluation{Step: complete.Steps, Tokens: complete.ConsumedTokens, NLLSum: 1, TargetTokens: 1, TextBytes: 1, Loss: 1, BitsPerByte: 1 / math.Ln2}
	if err = verifyCompletionFiles(complete, attempt.Begin, candidates, nil); err == nil || !strings.Contains(err.Error(), "without held-out pins") {
		t.Fatalf("unpinned artifact evaluation accepted: %v", err)
	}
}

func evaluateFixture(t *testing.T, mode string) (*Client, Begin) {
	t.Helper()
	raw, err := os.ReadFile("testdata/trainer.py")
	if err != nil {
		t.Fatal(err)
	}
	branch := fmt.Sprintf(`
elif command == 'evaluate':
    for line in sys.stdin:
        if json.loads(line)['kind'] == 'end': break
    mode = %q
    e = dict(step=0,tokens=0,nll_sum=2.0,target_tokens=2,text_bytes=2,loss=1.0,bits_per_byte=1/math.log(2))
    if mode == 'tokens': e['tokens'] = 4
    if mode == 'error': emit('error', error='cannot evaluate', error_class='configuration')
    else: emit('evaluate', evaluation=e)
    if mode == 'exit': sys.exit(3)
`, mode)
	client, err := Open(context.Background(), fixture(t, strings.Replace(string(raw), "\nelse:\n", branch+"\nelse:\n", 1)), nil)
	if err != nil {
		t.Fatal(err)
	}
	b := begin(t, client)
	b.Initialization = &training.WorkerInitialization{Path: filepath.Join(t.TempDir(), "model.safetensors")}
	return client, b
}

// Evaluate-only scores supplied weights at step zero on exactly the pinned
// held-out records; every precondition is checked before the trainer starts.
func TestEvaluateRejectionReasons(t *testing.T) {
	for mode, want := range map[string]string{
		"no-weights": "requires initial weights",
		"resume":     "no resume",
		"no-heldout": "held-out records",
		"records":    "evaluation records differ from pins",
		"begin":      "architecture/parameter hash mismatch",
		"tokens":     "step-zero metrics",
		"error":      "cannot evaluate",
		"exit":       "exit status 3",
	} {
		t.Run(mode, func(t *testing.T) {
			client, b := evaluateFixture(t, mode)
			records := evals()
			switch mode {
			case "no-weights":
				b.Initialization = nil
			case "resume":
				b.Resume = &Resume{}
			case "no-heldout":
				b.EvaluationSet, records = training.EvaluationSet{}, nil
			case "records":
				records[0].TextBytes = 3
			case "begin":
				b.ParametersSHA256 = digest("other")
			}
			evidence := len(client.Evidence())
			_, err := client.Evaluate(context.Background(), b, records)
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
			launched := len(client.Evidence()) != evidence
			if launched != (mode == "tokens" || mode == "error" || mode == "exit") {
				t.Fatalf("launch mismatch for %s: launched=%v", mode, launched)
			}
			if mode == "error" && training.WorkerErrorClass(err) != "configuration" {
				t.Fatalf("trainer error class lost: %v", err)
			}
		})
	}
}

func TestNonFiniteFrameTokensAreNumericalIntegrity(t *testing.T) {
	for _, token := range []string{"NaN", "Infinity", "-Infinity"} {
		t.Run(token, func(t *testing.T) {
			raw, err := os.ReadFile("testdata/trainer.py")
			if err != nil {
				t.Fatal(err)
			}
			code := strings.ReplaceAll(string(raw), "MODE = 'ok'", "MODE = 'nan-loss'")
			code = strings.ReplaceAll(code, "float('nan')", "float('"+token+"')")
			ctx := context.Background()
			req := fixture(t, code)
			c, err := Open(ctx, req, nil)
			if err != nil {
				t.Fatal(err)
			}
			_, err = c.Train(ctx, begin(t, c), evals(), source, nil)
			if training.WorkerErrorClass(err) != training.WorkerErrorNumericalIntegrity {
				t.Fatalf("expected numerical-integrity, got %v", err)
			}
		})
	}
}

func TestQuotedNonFiniteTokensAreNotNumbers(t *testing.T) {
	for _, raw := range []string{`{"message":"NaN Infinity -Infinity"}`, `{"message":"escaped \" NaN"}`, `{"NaN":"Infinity"}`} {
		var frame struct {
			Message string `json:"message,omitempty"`
			NaN     string `json:"NaN,omitempty"`
		}
		if err := strict([]byte(raw), &frame); err != nil {
			t.Fatalf("quoted tokens rejected: %v", err)
		}
	}
}
