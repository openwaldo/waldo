// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
)

// fourStepExternalFixture keeps the 128-token budget but halves the sequence
// length, so the run has four checkpoints and four held-out evaluations. The
// default artifact selection publishes the best held-out checkpoint.
func fourStepExternalFixture(t *testing.T) (Builder, Compose, PreparedStage) {
	t.Helper()
	b, c, _ := externalLifecycleFixture(t)
	c.Stages[0].Parameters.SequenceLength = 16
	c.Stages[0].Parameters.ArtifactSelection = ""
	p := preparedFixture(t, c.Stages[0])
	for i := range p.Inputs {
		p.Inputs[i].Corpus = "example"
	}
	return b, c, p
}

// rewriteExternalTrainer edits the fixture trainer in its read-only checkout.
// The fixture resolver pins a constant manifest hash, so identity is unchanged.
func rewriteExternalTrainer(t *testing.T, b Builder, c Compose, replacements ...string) {
	t.Helper()
	source, err := b.External.ResolveSource(context.Background(), "", c.Trainer.Source, "waldo-trainer", c.Trainer.Environment)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(source.Directory, "app.py")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	code := string(raw)
	for i := 0; i < len(replacements); i += 2 {
		if strings.Count(code, replacements[i]) != 1 {
			t.Fatalf("fixture trainer does not contain %q exactly once", replacements[i])
		}
		code = strings.Replace(code, replacements[i], replacements[i+1], 1)
	}
	if err = os.Chmod(source.Directory, 0755); err != nil {
		t.Fatal(err)
	}
	if err = os.Chmod(path, 0644); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, []byte(code), 0444); err != nil {
		t.Fatal(err)
	}
	if err = os.Chmod(source.Directory, 0555); err != nil {
		t.Fatal(err)
	}
}

func interruptAtCheckpoint(t *testing.T, b Builder, c Compose, p PreparedStage, name string, checkpoints int) Inspection {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	seen := 0
	b.Progress = func(progress Progress) {
		if progress.Training != nil && progress.Training.Kind == "checkpoint" {
			if seen++; seen == checkpoints {
				cancel()
			}
		}
	}
	if _, err := b.Compose(ctx, name, c, []PreparedStage{p}); err == nil {
		t.Fatal("expected interruption")
	}
	interrupted, err := Inspect(b.Root, name)
	if err != nil {
		t.Fatal(err)
	}
	if !HasRecoverableCheckpointFailure(interrupted) || len(interrupted.Runs[0].External.Checkpoints) != checkpoints {
		t.Fatalf("interruption did not persist %d checkpoints: %+v", checkpoints, interrupted.Runs)
	}
	return interrupted
}

// Resume starts from the latest durable checkpoint, and an earlier attempt's
// checkpoint remains a valid best-held-out selection after resume.
func TestExternalResumeUsesLatestCheckpointAndPriorEvidence(t *testing.T) {
	b, c, p := fourStepExternalFixture(t)
	interruptAtCheckpoint(t, b, c, p, "resumed", 2)
	resumed, err := b.Compose(context.Background(), "resumed", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	control, err := b.Compose(context.Background(), "control", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	run := resumed.Runs[0]
	if len(run.Attempts) != 2 || run.Attempts[1].ResumeStep != 2 {
		t.Fatalf("resume did not start at the latest checkpoint: %+v", run.Attempts)
	}
	// The fixture's held-out loss grows with the step, so step 1 (first attempt) is best.
	if run.Observation.Steps != 4 || run.Observation.SelectedCheckpoint.Step != 1 {
		t.Fatalf("selection: %+v", run.Observation)
	}
	if run.Observation.Artifacts[0].SHA256 != control.Runs[0].Observation.Artifacts[0].SHA256 {
		t.Fatal("resumed weights differ from control")
	}
}

// A resumed trainer cannot drop an evaluation WALDO observed in an earlier
// attempt and select a worse checkpoint in its place.
func TestExternalResumeKeepsEarlierAttemptEvaluations(t *testing.T) {
	b, c, p := fourStepExternalFixture(t)
	interruptAtCheckpoint(t, b, c, p, "resumed", 2)
	rewriteExternalTrainer(t, b, c,
		"for step in range(1, state['step'] + 1):", "for step in range(2 if begin['resume'] else 1, state['step'] + 1):",
		"or not evaluations else 1\n", "or not evaluations else (2 if begin['resume'] else 1)\n")
	_, err := b.Compose(context.Background(), "resumed", c, []PreparedStage{p})
	if err == nil || !strings.Contains(err.Error(), "completion changed or omitted observed evaluation") {
		t.Fatalf("dropped earlier evaluation accepted: %v", err)
	}
}

// Protocol integrity failures are terminal even after durable checkpoints; a
// failed external run is never resumed.
func TestExternalIntegrityFailureIsNotResumable(t *testing.T) {
	for name, frame := range map[string]string{"malformed": "print('not a frame', flush=True)", "unknown": "emit('surprise')"} {
		t.Run(name, func(t *testing.T) {
			b, c, p := externalLifecycleFixture(t)
			rewriteExternalTrainer(t, b, c, "    emit('event', event=dict(kind='checkpoint',", "    if step == 2: "+frame+"\n    emit('event', event=dict(kind='checkpoint',")
			if _, err := b.Compose(context.Background(), "broken", c, []PreparedStage{p}); err == nil {
				t.Fatal("invalid frame accepted")
			}
			failed, err := Inspect(b.Root, "broken")
			if err != nil {
				t.Fatal(err)
			}
			if failed.Runs[0].State != RunFailed || len(failed.Runs[0].External.Checkpoints) != 1 || HasRecoverableCheckpointFailure(failed) {
				t.Fatalf("integrity failure recorded as recoverable: %+v", failed.Runs[0])
			}
			if _, err = b.Compose(context.Background(), "broken", c, []PreparedStage{p}); err == nil || !strings.Contains(err.Error(), "cannot resume") {
				t.Fatalf("failed run resumed: %v", err)
			}
		})
	}
}

// A retryable failure before the first durable checkpoint has nothing to
// resume from, so the run is failed rather than interrupted.
func TestExternalFailureBeforeCheckpointIsNotInterrupted(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	rewriteExternalTrainer(t, b, c, "assert command in ('train', 'evaluate')\n", "assert command in ('train', 'evaluate')\nif command == 'train': sys.exit(4)\n")
	if _, err := b.Compose(context.Background(), "crashed", c, []PreparedStage{p}); err == nil {
		t.Fatal("crash accepted")
	}
	failed, err := Inspect(b.Root, "crashed")
	if err != nil {
		t.Fatal(err)
	}
	if failed.Runs[0].State != RunFailed || len(failed.Runs[0].External.Checkpoints) != 0 {
		t.Fatalf("crash before checkpoint recorded as %s", failed.Runs[0].State)
	}
}

// Resume compares the recorded execution evidence before loading a checkpoint.
func TestExternalResumeRefusesChangedExecution(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	interruptAtCheckpoint(t, b, c, p, "resumed", 1)
	ensure := b.External.EnsureEnvironment
	b.External.EnsureEnvironment = func(ctx context.Context, s application.ResolvedSource, n, py, cache string) (pythonenv.Result, error) {
		r, err := ensure(ctx, s, n, py, cache)
		r.Run.ExternalEnvironmentEvidence.InstallerVersion = "changed"
		return r, err
	}
	if _, err := b.Compose(context.Background(), "resumed", c, []PreparedStage{p}); err == nil || !strings.Contains(err.Error(), "external resume parameters, execution or data changed") {
		t.Fatalf("changed execution resumed: %v", err)
	}
}

// Evaluate-only scores the model's current weights with the trainer's own
// measurement, always as one process, and records no run.
func TestExternalEvaluateScoresCurrentWeights(t *testing.T) {
	b, c, p := externalLifecycleFixture(t)
	trained, err := b.Compose(context.Background(), "scored", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	rewriteExternalTrainer(t, b, c, "    emit('evaluate', evaluation=evaluation(0, 0))\n",
		"    e = evaluation(0, 0)\n    e.update(loss=e['loss'] * 1.25, nll_sum=e['nll_sum'] * 1.25, bits_per_byte=e['bits_per_byte'] * 1.25)\n    emit('evaluate', evaluation=e)\n")
	// A distributed training configuration must not leak into scoring.
	b.External.Profile = "distributed"
	b.External.World = applaunch.World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}
	result, err := b.Evaluate(context.Background(), "scored", p)
	if err != nil {
		t.Fatal(err)
	}
	if result.Loss != 1.25 || result.WeightsSHA256 != trained.Runs[0].Observation.Artifacts[0].SHA256 {
		t.Fatalf("evaluation: %+v", result)
	}
	after, err := Inspect(b.Root, "scored")
	if err != nil {
		t.Fatal(err)
	}
	if len(after.Runs) != len(trained.Runs) || len(after.Runs[0].Attempts) != len(trained.Runs[0].Attempts) {
		t.Fatal("evaluate-only recorded a run")
	}
}

// Evaluate-only refuses when the trainer, environment or tokenizer application
// it would launch differs from the model's plan.
func TestExternalEvaluateRefusesChangedApplications(t *testing.T) {
	for _, mode := range []string{"tree", "environment", "tokenizer", "source"} {
		t.Run(mode, func(t *testing.T) {
			b, c, p := externalLifecycleFixture(t)
			if mode == "tokenizer" {
				b, c, p = tokenizerLifecycleFixture(t, false, false)
			}
			if _, err := b.Compose(context.Background(), "model", c, []PreparedStage{p}); err != nil {
				t.Fatal(err)
			}
			want := "evaluation application identity changed"
			resolve, ensure := b.External.ResolveSource, b.External.EnsureEnvironment
			switch mode {
			case "tree", "tokenizer":
				changed := "waldo-trainer"
				if mode == "tokenizer" {
					changed, want = "waldo-tokenizer", "evaluation tokenizer identity changed"
				}
				b.External.ResolveSource = func(ctx context.Context, cache string, s application.Source, kind, env string) (application.ResolvedSource, error) {
					r, err := resolve(ctx, cache, s, kind, env)
					if kind == changed {
						r.Tree = strings.Repeat("e", 40)
					}
					return r, err
				}
			case "environment":
				b.External.EnsureEnvironment = func(ctx context.Context, s application.ResolvedSource, n, py, cache string) (pythonenv.Result, error) {
					r, err := ensure(ctx, s, n, py, cache)
					r.Identity.LockSHA256 = strings.Repeat("f", 64)
					return r, err
				}
			case "source":
				other := c
				trainer := *c.Trainer
				trainer.Source.Commit = strings.Repeat("9", 40)
				other.Trainer = &trainer
				if err := b.CheckEvaluation(context.Background(), "model", other); err == nil || !strings.Contains(err.Error(), "same external trainer source") {
					t.Fatalf("other trainer source accepted: %v", err)
				}
				if err := b.CheckEvaluation(context.Background(), "model", c); err != nil {
					t.Fatal(err)
				}
				return
			}
			if _, err := b.Evaluate(context.Background(), "model", p); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("expected %q, got %v", want, err)
			}
		})
	}
}
