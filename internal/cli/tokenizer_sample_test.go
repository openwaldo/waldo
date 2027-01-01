// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"slices"
	"testing"

	waldotokenizer "github.com/openwaldo/waldo/internal/tokenizer"
)

func TestTokenizerSamplesStopAtUTF8Boundary(t *testing.T) {
	records := preflightFixtureSource{{ID: "b", Text: "ab"}, {ID: "a", Text: "中文"}, {ID: "c", Text: "x"}}
	for _, tc := range []struct {
		limit int64
		want  []waldotokenizer.Sample
	}{
		{1, []waldotokenizer.Sample{{ID: "b", Text: "a"}}},
		{2, []waldotokenizer.Sample{{ID: "b", Text: "ab"}}},
		{4, []waldotokenizer.Sample{{ID: "b", Text: "ab"}}},
		{6, []waldotokenizer.Sample{{ID: "b", Text: "ab"}, {ID: "a", Text: "中"}}},
		{9, []waldotokenizer.Sample{{ID: "b", Text: "ab"}, {ID: "a", Text: "中文"}, {ID: "c", Text: "x"}}},
	} {
		got, err := collectTokenizerSamples(t.Context(), records, tc.limit)
		if err != nil || !slices.Equal(got, tc.want) {
			t.Errorf("limit %d: samples = %+v, err = %v, want %+v", tc.limit, got, err, tc.want)
		}
	}
}
