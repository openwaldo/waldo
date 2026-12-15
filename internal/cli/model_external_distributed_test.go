// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/spf13/cobra"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/training"
)

func TestHostfileStageReadyRetainsExitError(t *testing.T) {
	s := hostfileSession{ctx: context.Background()}
	w := hostfileWorker{host: "gpu-2", ready: make(chan hostfileStageReady, 1), done: make(chan struct{}), err: errors.New("exit status 17")}
	close(w.done)
	p := model.MultiNodePlan{RunID: "run", Stage: "stage", StageOrdinal: 2, StageCount: 3}
	if err := s.awaitStageReady(&w, p); err == nil || !strings.Contains(err.Error(), "gpu-2 exited before acknowledging stage 2/3: exit status 17") {
		t.Fatal(err)
	}
	w.ready <- hostfileStageReady{Schema: 1, RunID: "run", Stage: "stage", StageOrdinal: 2, StageCount: 3}
	if err := s.awaitStageReady(&w, p); err != nil {
		t.Fatal("acknowledged exit rejected:", err)
	}
}
func TestExternalHostfileEnvelopeRefusesNativeReaders(t *testing.T) {
	p := model.MultiNodePlan{Kind: model.ExternalMultiNodePlanKind, Schema: model.MultiNodePlanSchema, RunID: "run", StageOrdinal: 1, StageCount: 1, Nodes: 2, External: &model.ExternalNodePlan{}}
	if err := validateStreamedMultiNodePlan(p, training.Cluster{Nodes: 2}, ""); err != nil {
		t.Fatal(err)
	}
	p.Kind = model.MultiNodePlanKind
	if err := validateStreamedMultiNodePlan(p, training.Cluster{Nodes: 2}, ""); err == nil {
		t.Fatal("external payload accepted with native kind")
	}
}
func TestExternalHostfileWorkerCarriesComposeAndGDR(t *testing.T) {
	s := hostfileSession{externalCompose: `{"trainer":{"environment":"cuda"}}`, cluster: training.Cluster{Nodes: 2, GDRLevel: "sys"}}
	args := strings.Join(s.workerArguments(1, true), " ")
	for _, want := range []string{"--external-compose-json", s.externalCompose, "--application-python", "--nccl-gdr-level sys", "--check"} {
		if !strings.Contains(args, want) {
			t.Fatalf("missing %s: %s", want, args)
		}
	}
}

func TestExternalLaunchOptions(t *testing.T) {
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	for _, tc := range []struct {
		profile string
		procs   int
		valid   bool
	}{{"distributed", 2, true}, {"single-process", 1, true}, {"single-process", 2, false}, {"distributed", 0, false}, {"distributed", -1, false}, {"unknown", 1, false}} {
		t.Run(fmt.Sprintf("%s-%d", tc.profile, tc.procs), func(t *testing.T) {
			command := &cobra.Command{Use: "train"}
			command.Flags().String("launch-profile", tc.profile, "")
			command.Flags().Int("processes-per-node", tc.procs, "")
			b := model.Builder{}
			err := configureExternalLaunch(Context{Command: command}, &b, training.Cluster{})
			if (err == nil) != tc.valid {
				t.Fatalf("options: %v", err)
			}
			if tc.valid && b.External.World.WorldSize != tc.procs {
				t.Fatal(b.External.World)
			}
		})
	}
	b := model.Builder{}
	if err := configureExternalLaunch(Context{}, &b, training.Cluster{Nodes: 2, WorldSize: 4, Rendezvous: "host:1234"}); err == nil {
		t.Fatal("manual external cluster accepted")
	}
	b.MultiNode.Publish = func(model.MultiNodePlan) error { return nil }
	if err := configureExternalLaunch(Context{}, &b, training.Cluster{Nodes: 2, WorldSize: 4, Rendezvous: "host:1234"}); err != nil {
		t.Fatal(err)
	}
	if b.External.Profile != "distributed" || b.External.World.ProcessesPerNode != 2 {
		t.Fatal(b.External)
	}
}

func TestHostfileExternalProbeValidatesEvidence(t *testing.T) {
	for _, mode := range []string{"valid", "missing", "rank", "secret"} {
		t.Run(mode, func(t *testing.T) {
			launch := training.ExternalLaunch{Profile: "distributed", Launcher: "torchrun", Directory: "$SOURCE", Argv: []string{"--node-rank=1", "--nnodes=2", "--nproc-per-node=1"}, Environment: map[string]string{}}
			if mode == "rank" {
				launch.Argv[0] = "--node-rank=0"
			}
			if mode == "secret" {
				launch.Environment["AWS_SECRET_ACCESS_KEY"] = "sentinel"
			}
			report := externalHostReport{TorchTitanHost: training.TorchTitanHost{Accelerators: []training.Accelerator{{Model: "fixture"}}}, Launches: []training.ExternalLaunch{{Profile: "distributed", Launcher: "python", Directory: "$SOURCE"}, launch}}
			if mode == "missing" {
				report.Launches = nil
			}
			raw, err := json.Marshal(report)
			if err != nil {
				t.Fatal(err)
			}
			dir := t.TempDir()
			response := filepath.Join(dir, "report.json")
			wrapper := filepath.Join(dir, "wrapper")
			if err = os.WriteFile(response, raw, 0600); err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(wrapper, []byte("#!/bin/sh\ncat "+shellQuote(response)+"\n"), 0700); err != nil {
				t.Fatal(err)
			}
			s := hostfileSession{ctx: context.Background(), externalCompose: "{}", hostfile: trainingHostfile{Wrapper: wrapper}, cluster: training.Cluster{Nodes: 2}}
			_, err = s.probeHost("gpu-1", 1)
			if mode == "valid" {
				if err != nil || len(s.externalLaunches) != 2 {
					t.Fatalf("evidence: %v", err)
				}
			} else if err == nil || !strings.Contains(err.Error(), "gpu-1") {
				t.Fatalf("accepted %s: %v", mode, err)
			}
		})
	}
}
