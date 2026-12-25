// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"context"
	"io"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/lookaside"
	waldotokenizer "github.com/openwaldo/waldo/internal/tokenizer"
)

// Code repeats whole files across repositories; the sample takes each content once.
func TestATokenizerSampleTakesRepeatedContentOnce(t *testing.T) {
	text, other := "harbor lanterns seawall at dusk", "harbor lights at dawn"
	bom := seedCorpus(t, text, other, text)
	cache, err := lookaside.DefaultCache()
	if err != nil {
		t.Fatal(err)
	}
	trained, err := trainTokenizerArtifact(context.Background(), bom, cache, 262, 1<<20, 42, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(len(text) + len(other)); trained.Artifact.TrainingBytes != want {
		t.Fatalf("trained on %d bytes, want %d", trained.Artifact.TrainingBytes, want)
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
