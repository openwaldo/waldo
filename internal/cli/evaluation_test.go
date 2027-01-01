// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/openwaldo/waldo/internal/evaluation"
)

func TestGateResultReportsFailureInBothOutputModes(t *testing.T) {
	for _, passed := range []bool{false, true} {
		for _, structured := range []bool{false, true} {
			gate := evaluation.GateReport{Promotion: evaluation.Promotion{Passed: passed}}
			var stdout bytes.Buffer
			err := writeGateResult(Context{JSON: structured}, &stdout, "test", "gate.json", gate)
			if (err == nil) != passed {
				t.Errorf("json=%t passed=%t: got error %v", structured, passed, err)
			}
			if structured {
				var response struct {
					Output string                `json:"output"`
					Gate   evaluation.GateReport `json:"gate"`
				}
				if err := json.Unmarshal(stdout.Bytes(), &response); err != nil || response.Output != "gate.json" || response.Gate.Promotion.Passed != passed {
					t.Errorf("unexpected gate output %q: %v", stdout.String(), err)
				}
			}
		}
	}
}
