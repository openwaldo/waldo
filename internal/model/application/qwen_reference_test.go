// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package application

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestQwenReferenceConfiguration(t *testing.T) {
	root := "../../../examples/trainers/qwen3-hf"
	for _, test := range []struct {
		path string
		good map[string]any
		bad  []map[string]any
	}{
		{"parameters.json", map[string]any{"precision": "bf16", "lr_schedule": "cosine", "warmup_steps": 2}, []map[string]any{{"precision": "fp16"}, {"lr_schedule": "unknown"}, {"warmup_steps": -1}}},
		{"qwen3_hf/qwen_tokenizer/configuration.json", map[string]any{"tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"}, []map[string]any{{}, {"tokenizer.json": "wrong"}}},
	} {
		t.Run(test.path, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join(root, test.path))
			if err != nil {
				t.Fatal(err)
			}
			schema, err := CompileSchema(raw, false)
			if err != nil {
				t.Fatal(err)
			}
			if err := schema.Validate(test.good); err != nil {
				t.Fatal(err)
			}
			for _, bad := range test.bad {
				if err := schema.Validate(bad); err == nil {
					t.Fatalf("accepted %v", bad)
				}
			}
			if test.path != "parameters.json" {
				first, _ := json.Marshal(test.good)
				test.good["cache_path"] = "/host/cache"
				if err := schema.Validate(test.good); err == nil {
					t.Fatal("accepted machine path into identity")
				}
				delete(test.good, "cache_path")
				test.good["tokenizer.json"] = "changed"
				second, _ := json.Marshal(test.good)
				if Digest(first) == Digest(second) {
					t.Fatal("asset change did not change identity")
				}
			}
		})
	}
}
