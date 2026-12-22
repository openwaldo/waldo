// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package trainerapp

import (
	"context"
	"fmt"
	"github.com/openwaldo/waldo/internal/training"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvaluateProtocol(t *testing.T) {
	for _, mode := range []string{"ok", "step", "counts", "nll", "nonfinite", "extra", "error"} {
		t.Run(mode, func(t *testing.T) {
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
    if mode == 'step': e['step'] = 1
    if mode == 'counts': e['target_tokens'] = 3
    if mode == 'nll': e['nll_sum'] = 3
    if mode == 'nonfinite': e['loss'] = float('nan')
    if mode == 'error': emit('error', error='cannot evaluate', error_class='configuration')
    else: emit('evaluate', evaluation=e)
    if mode == 'extra': emit('evaluate', evaluation=e)
`, mode)
			code := strings.Replace(string(raw), "\nelse:\n", branch+"\nelse:\n", 1)
			req := fixture(t, code)
			client, err := Open(context.Background(), req, nil)
			if err != nil {
				t.Fatal(err)
			}
			b := begin(t, client)
			b.Initialization = &training.WorkerInitialization{Path: filepath.Join(t.TempDir(), "model.safetensors")}
			result, err := client.Evaluate(context.Background(), b, evals())
			if mode == "ok" {
				if err != nil || result.Step != 0 || result.Loss != 1 {
					t.Fatalf("%+v %v", result, err)
				}
			} else if err == nil {
				t.Fatal("accepted invalid evaluation")
			}
		})
	}
}
func TestOpenUsesStaticSchemasWithoutExecutingTrainer(t *testing.T) {
	req := fixture(t, "raise RuntimeError('must not run')")
	if _, err := Open(context.Background(), req, []string{"causal-language-modeling"}); err != nil {
		t.Fatal(err)
	}
	req.Source.Manifest.Commands.Evaluate = ""
	if _, err := Open(context.Background(), req, nil); err == nil {
		t.Fatal("missing evaluate accepted")
	}
}
func TestLedgerOutsideTrainerHome(t *testing.T) {
	ctx, req := setup(t, "ok")
	client, err := Open(ctx, req, nil)
	if err != nil {
		t.Fatal(err)
	}
	b := begin(t, client)
	b.CheckpointDirectory = filepath.Join(req.Scratch, "durable")
	if _, err = client.Train(ctx, b, evals(), source, nil); err == nil || !strings.Contains(err.Error(), "outside trainer HOME") {
		t.Fatalf("unsafe ledger accepted: %v", err)
	}
}
