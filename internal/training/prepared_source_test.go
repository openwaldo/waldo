// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package training

import (
	"context"
	"reflect"
	"testing"
)

func TestExternalPreparedPartialBatchAndResume(t *testing.T) {
	records := staticRecordSource{{ID: "one", Corpus: "books", Tokens: []int{3, 4, 5, 6, 7}, LossMask: []bool{true, true, true, true, true, true}}}
	data := ExternalDataParameters{Steps: 2, GlobalBatchSequences: 2, SequenceLength: 2}
	spec := TokenizerSpec{VocabularySize: 10, EOSID: 2, PadID: 0}
	var full []PreparedSequence
	stream, err := NewPreparedSequenceSource(records, data, spec, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = stream(context.Background(), func(s PreparedSequence) error { full = append(full, s); return nil }); err != nil {
		t.Fatal(err)
	}
	if len(full) != 4 || full[3].Ordinal != 3 || len(full[3].Consumption) != 0 || anyMask(full[3].LossMask) {
		t.Fatalf("bad final padding: %+v", full)
	}
	for _, token := range full[3].Tokens {
		if token != spec.PadID {
			t.Fatal("nonpad token")
		}
	}
	var resumed []PreparedSequence
	stream, err = NewPreparedSequenceSource(records, data, spec, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err = stream(context.Background(), func(s PreparedSequence) error { resumed = append(resumed, s); return nil }); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(resumed, full[2:]) {
		t.Fatal("resume changed packed suffix")
	}
	data.Steps = 3
	stream, err = NewPreparedSequenceSource(records, data, spec, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = stream(context.Background(), func(PreparedSequence) error { return nil }); err == nil {
		t.Fatal("invented a missing step")
	}
}
