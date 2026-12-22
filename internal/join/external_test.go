// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package join

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestJoinRefusesExternalTrainerBeforeReadingJoinPlan(t *testing.T) {
	text := `kind: waldo-model-compose
schema: 1
trainer:
  source: {repository: 'https://example.com/trainer.git', commit: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', path: '.'}
  environment: cpu
architecture: {custom: 1}
stages:
  - name: test
    type: pre-training
    objective: causal-language-modeling
    corpora: [example]
    parameters: {tokens: 64, batch_size: 1, sequence_length: 32, external_trainer_parameters: {}}
`
	path := filepath.Join(t.TempDir(), "run.yaml")
	if err := os.WriteFile(path, []byte(text), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRun(path); err == nil || !strings.Contains(err.Error(), "model join does not support external") {
		t.Fatalf("join refusal: %v", err)
	}
}
