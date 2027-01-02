// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	waldotokenizer "github.com/openwaldo/waldo/internal/tokenizer"
)

func TestTrainTokenizerChecksOutputBeforeResolvingCorpus(t *testing.T) {
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	books := filepath.Join(fixtureCLIIndex(t), "books")
	directory := t.TempDir()
	existing := filepath.Join(directory, "tokenizer.json")
	if err := os.WriteFile(existing, []byte("keep"), 0o644); err != nil {
		t.Fatal(err)
	}
	dangling := filepath.Join(directory, "dangling.json")
	if err := os.Symlink(filepath.Join(directory, "absent.json"), dangling); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		args []string
		want string
	}{
		{[]string{"--output", existing}, existing + " already exists; use --force to replace it"},
		{[]string{"--output", dangling}, dangling + " already exists; use --force to replace it"},
		{[]string{"--output", directory, "--force"}, "--output " + directory + " is a directory"},
		{[]string{"--output", filepath.Join(directory, "missing", "tokenizer.json")}, "--output directory: stat " + filepath.Join(directory, "missing") + ": no such file or directory"},
		{[]string{"--output", filepath.Join(existing, "tokenizer.json")}, "--output directory " + existing + " is not a directory"},
	} {
		var stdout, stderr bytes.Buffer
		code := Run(append([]string{"model", "train-tokenizer", books}, test.args...), &stdout, &stderr)
		if code != 1 || stderr.String() != "Error: "+test.want+"\n" {
			t.Errorf("%v: code = %d, stderr = %q, want error %q", test.args, code, stderr.String(), test.want)
		}
	}
	if data, err := os.ReadFile(existing); err != nil || string(data) != "keep" {
		t.Fatalf("existing output = %q, %v", data, err)
	}
}

func TestTokenizerCompressionGateBoundsTokenInflation(t *testing.T) {
	baseline := waldotokenizer.Comparison{Tokenizer: "r50k", Bytes: 400, Tokens: 100, BytesPerToken: 4}
	if err := validateTokenizerCompression([]waldotokenizer.Comparison{baseline, {Tokenizer: "candidate", Bytes: 400, Tokens: 110, BytesPerToken: 400.0 / 110}}, 0.10); err != nil {
		t.Fatal(err)
	}
	if err := validateTokenizerCompression([]waldotokenizer.Comparison{baseline, {Tokenizer: "candidate", Bytes: 400, Tokens: 90, BytesPerToken: 400.0 / 90}}, 0.10); err != nil {
		t.Fatal(err)
	}
	err := validateTokenizerCompression([]waldotokenizer.Comparison{baseline, {Tokenizer: "candidate", Bytes: 400, Tokens: 111, BytesPerToken: 400.0 / 111}}, 0.10)
	if err == nil || !strings.Contains(err.Error(), "more tokens than r50k") {
		t.Fatalf("token inflation error = %v", err)
	}
}
