// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package training

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestExternalSharedDataMatchesNative(t *testing.T) {
	for _, profile := range []string{ShuffledProfile, BalancedProfile, WeightedProfile} {
		p := Parameters{Profile: profile, Tokens: 129, BatchSize: 2, SequenceLength: 32, Seed: 7, LearningRate: .001}
		if profile == WeightedProfile {
			p.CorpusWeights = map[string]uint64{"example": 2}
		}
		native, err := ResolveParameters(p)
		if err != nil {
			t.Fatal(err)
		}
		p.LearningRate = 0
		p.ExternalTrainerParameters = map[string]any{"optimizer": "opaque"}
		external, err := ResolveExternalParameters(p, false, 0)
		if err != nil {
			t.Fatal(err)
		}
		native.LearningRate = 0
		native.GradientAccumulation = 0
		native.ComputePrecision = ""
		native.Optimizer = Optimizer{}
		native.Schedule = Schedule{}
		native.ExternalTrainerParameters = p.ExternalTrainerParameters
		if !reflect.DeepEqual(native, external) {
			t.Fatalf("shared data changed: %+v / %+v", native, external)
		}
		if err := ValidateResolvedExternalParameters(external); err != nil {
			t.Fatal(err)
		}
		data, _ := json.Marshal(external)
		for _, field := range []string{`"learning_rate"`, `"schedule"`, `"compute_precision"`} {
			if strings.Contains(string(data), field) {
				t.Fatalf("built-in field in external record: %s", data)
			}
		}
	}
}
func TestExternalSharedValidationAndEpochs(t *testing.T) {
	p := Parameters{Epochs: 2, BatchSize: 2, SequenceLength: 32, ExternalTrainerParameters: map[string]any{}}
	if _, err := ResolveExternalParameters(p, false, 0); err == nil {
		t.Fatal("unresolved epoch accepted")
	}
	if _, err := ResolveExternalParameters(p, true, 0); err != nil {
		t.Fatal(err)
	}
	resolved, err := ResolveExternalParameters(p, false, 8)
	if err != nil || resolved.Steps != 8 {
		t.Fatalf("epoch resolution: %+v %v", resolved, err)
	}
	for name, change := range map[string]func(*Parameters){
		"zero-batch":        func(p *Parameters) { p.BatchSize = 0; p.Tokens = 100; p.Epochs = 0 },
		"negative-sequence": func(p *Parameters) { p.SequenceLength = -1 },
		"reserved-seed":     func(p *Parameters) { p.ExternalTrainerParameters = map[string]any{"seed": 9} },
		"optimizer":         func(p *Parameters) { p.Optimizer = "sgd" },
		"schedule":          func(p *Parameters) { p.Schedule = "custom" },
		"evaluation":        func(p *Parameters) { x := 1.0; p.EvaluationFraction = &x },
		"selection":         func(p *Parameters) { p.ArtifactSelection = "invalid" },
	} {
		t.Run(name, func(t *testing.T) {
			bad := p
			change(&bad)
			if _, err := ResolveExternalParameters(bad, true, 0); err == nil {
				t.Fatal("invalid shared policy accepted")
			}
		})
	}
}
func TestExternalLaunchEvidenceRejectsPrivateValues(t *testing.T) {
	e := ExternalExecution{Profile: "single-process", Batch: ExternalBatch{MicroBatchSequences: 2, AccumulationSteps: 1}, Launches: []ExternalLaunch{{Directory: "$SOURCE", Argv: []string{"$ENV/bin/python", "-E", "-s", "-m", "trainer", "train"}, Environment: map[string]string{"HOME": "$HOME", "PATH": "$ENV/bin", "PYTHONNOUSERSITE": "1"}}}}
	if err := e.Validate(1, 2); err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"/home/private/python", "https://user:secret@example.com/train", "--cache=/home/private"} {
		changed := e
		changed.Launches = append([]ExternalLaunch(nil), e.Launches...)
		changed.Launches[0].Argv = []string{value}
		if err := changed.Validate(1, 2); err == nil {
			t.Fatalf("private argv accepted: %s", value)
		}
	}
	e.Launches[0].Environment = map[string]string{"HF_TOKEN": "secret"}
	if err := e.Validate(1, 2); err == nil {
		t.Fatal("credentials accepted")
	}
}

func TestExternalLaunchRedaction(t *testing.T) {
	launch := ExternalLaunch{Profile: "single-process", Directory: "/private/source", Argv: []string{"/private/env/bin/python", "-E", "-s", "-m", "trainer", "train"}, Environment: map[string]string{"HOME": "/private/home", "PATH": "/private/env/bin"}}
	redacted, err := RedactExternalLaunch(launch, "/private/source", "/private/env", "/private/home")
	if err != nil {
		t.Fatal(err)
	}
	data, _ := json.Marshal(redacted)
	if strings.Contains(string(data), "/private") {
		t.Fatalf("private path published: %s", data)
	}
	if redacted.Directory != "$SOURCE" || redacted.Argv[0] != "$ENV/bin/python" {
		t.Fatalf("logical paths missing: %+v", redacted)
	}
	launch.Argv = append(launch.Argv, "--token=secret")
	if _, err := RedactExternalLaunch(launch, "/private/source", "/private/env", "/private/home"); err == nil {
		t.Fatal("secret argument published")
	}
}
