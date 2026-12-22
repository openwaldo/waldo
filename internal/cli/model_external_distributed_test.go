// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package cli

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/openwaldo/waldo/internal/lookaside"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/trainerapp"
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
	for mode, want := range map[string]string{
		"valid":      "",
		"missing":    "host gpu-1 omitted external launch evidence",
		"single":     "host gpu-1 omitted external launch evidence",
		"rank":       "host gpu-1 returned inconsistent external topology",
		"nodes":      "host gpu-1 returned inconsistent external topology",
		"processes":  "host gpu-1 returned inconsistent external topology",
		"profile":    "host gpu-1 returned inconsistent external topology",
		"duplicate":  "host gpu-1 omitted a unique torchrun launch",
		"no-trainer": "host gpu-1 omitted a unique torchrun launch",
		"secret":     "host gpu-1 launch evidence: external launch environment key \"AWS_SECRET_ACCESS_KEY\" is not publishable",
		"directory":  "host gpu-1 launch evidence: external launch cwd must use $SOURCE",
	} {
		t.Run(mode, func(t *testing.T) {
			launch := training.ExternalLaunch{Profile: "distributed", Launcher: "torchrun", Directory: "$SOURCE", Argv: []string{"--node-rank=1", "--nnodes=2", "--nproc-per-node=1"}, Environment: map[string]string{}}
			resolve := training.ExternalLaunch{Profile: "distributed", Launcher: "python", Directory: "$SOURCE"}
			switch mode {
			case "rank":
				launch.Argv[0] = "--node-rank=0"
			case "nodes":
				launch.Argv[1] = "--nnodes=3"
			case "processes":
				launch.Argv[2] = "--nproc-per-node=2"
			case "profile":
				launch.Profile = "single-process"
			case "secret":
				launch.Environment["AWS_SECRET_ACCESS_KEY"] = "sentinel"
			case "directory":
				resolve.Directory = "/home/operator/source"
			case "no-trainer":
				launch = resolve
			}
			report := externalHostReport{TorchTitanHost: training.TorchTitanHost{Accelerators: []training.Accelerator{{Model: "fixture"}}}, Launches: []training.ExternalLaunch{resolve, launch}}
			switch mode {
			case "missing":
				report.Launches = nil
			case "single":
				report.Launches = []training.ExternalLaunch{launch}
			case "duplicate":
				report.Launches = append(report.Launches, launch)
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
			host, err := s.probeHost("gpu-1", 1)
			if want == "" {
				if err != nil || len(s.externalLaunches) != 2 || s.externalLaunches[1].Launcher != "torchrun" || len(host.Accelerators) != 1 {
					t.Fatalf("evidence: %v %+v", err, s.externalLaunches)
				}
			} else if err == nil || err.Error() != want {
				t.Fatalf("accepted %s: %v, want %q", mode, err, want)
			} else if len(s.externalLaunches) != 0 {
				t.Fatal("rejected evidence was retained for the run BOM")
			}
		})
	}
}

func TestExternalWorldFromCluster(t *testing.T) {
	world, err := externalWorld(training.Cluster{Nodes: 2, NodeRank: 1, WorldSize: 4, Rendezvous: "10.0.0.1:29500"})
	if err != nil {
		t.Fatal(err)
	}
	if want := (applaunch.World{Nodes: 2, NodeRank: 1, ProcessesPerNode: 2, WorldSize: 4, MasterAddress: "10.0.0.1", MasterPort: 29500}); world != want {
		t.Fatalf("world = %+v, want %+v", world, want)
	}
	for _, cluster := range []training.Cluster{
		{Nodes: 0, WorldSize: 2, Rendezvous: "h:1"},
		{Nodes: 2, WorldSize: 0, Rendezvous: "h:1"},
		{Nodes: 2, WorldSize: 5, Rendezvous: "h:1"},
		{Nodes: 2, WorldSize: 4, Rendezvous: "h"},
		{Nodes: 2, WorldSize: 4, Rendezvous: "h:port"},
	} {
		if world, err := externalWorld(cluster); err == nil {
			t.Fatalf("%+v accepted as %+v", cluster, world)
		}
	}
}

func TestExternalHostfileWorkerArgumentsPairValues(t *testing.T) {
	t.Setenv("WALDO_APPLICATION_PYTHON", "/opt/bootstrap/bin/python3")
	native := hostfileSession{cluster: training.Cluster{Nodes: 2, GDRLevel: "sys"}}
	for _, arg := range native.workerArguments(1, false) {
		if arg == "--external-compose-json" || arg == "--application-python" {
			t.Fatalf("native worker received external argument %s", arg)
		}
	}
	external := hostfileSession{cluster: native.cluster, externalCompose: `{"trainer":{"environment":"cuda"}}`}
	args := external.workerArguments(1, false)
	values := map[string]string{}
	for i := 0; i+1 < len(args); i++ {
		if strings.HasPrefix(args[i], "--") {
			values[args[i]] = args[i+1]
		}
	}
	if values["--external-compose-json"] != external.externalCompose || values["--application-python"] != "/opt/bootstrap/bin/python3" {
		t.Fatalf("worker arguments = %q", args)
	}
	if nativeArgs, externalArgs := native.workerArguments(1, true), external.workerArguments(1, true); !slices.Equal(externalArgs[:len(nativeArgs)-1], nativeArgs[:len(nativeArgs)-1]) || externalArgs[len(externalArgs)-1] != "--check" {
		t.Fatalf("external worker changed native arguments:\n%q\n%q", nativeArgs, externalArgs)
	}
}

func TestExternalSecondaryPlanRejectsEnvelopeMismatch(t *testing.T) {
	cache, err := lookaside.NewCache(t.TempDir(), nil, lookaside.WithPersistentStorage(t.TempDir(), 1<<20))
	if err != nil {
		t.Fatal(err)
	}
	valid := func() model.MultiNodePlan {
		node := &model.ExternalNodePlan{Begin: trainerapp.Begin{RunID: "run", Stage: "pretrain", World: applaunch.World{Nodes: 2, ProcessesPerNode: 1, WorldSize: 2}}, BOM: model.RunBOM{ID: "run"}}
		return model.MultiNodePlan{RunID: "run", Stage: "pretrain", External: node}
	}
	cluster := training.Cluster{Nodes: 2, NodeRank: 1}
	if err := runExternalSecondaryPlan(Context{}, cluster, valid(), nil, t.TempDir(), io.Discard, io.Discard); err == nil || err.Error() != "external secondary requires node-local cache" {
		t.Fatalf("nil cache: %v", err)
	}
	for name, mutate := range map[string]func(*model.MultiNodePlan){
		"begin run":   func(p *model.MultiNodePlan) { p.External.Begin.RunID = "other" },
		"begin stage": func(p *model.MultiNodePlan) { p.External.Begin.Stage = "other" },
		"bom run":     func(p *model.MultiNodePlan) { p.External.BOM.ID = "other" },
		"nodes":       func(p *model.MultiNodePlan) { p.External.Begin.World.Nodes = 3 },
	} {
		t.Run(name, func(t *testing.T) {
			plan := valid()
			mutate(&plan)
			if err := runExternalSecondaryPlan(Context{}, cluster, plan, cache, t.TempDir(), io.Discard, io.Discard); err == nil || err.Error() != "external stage envelope mismatch" {
				t.Fatalf("error = %v", err)
			}
		})
	}
}

func TestHostfileStagesExternalCheckpointAndInitialization(t *testing.T) {
	installLocalSSH(t)
	session := newStagingSession(t, privateScratch(t))
	local := t.TempDir()
	files := map[string]string{"step-2/manifest.json": "manifest", "step-2/weights.safetensors": "weights", "step-2/private/state.pt": "state", "step-1/manifest.json": "older"}
	for name, content := range files {
		path := filepath.Join(local, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	base := filepath.Join(t.TempDir(), "base.safetensors")
	if err := os.WriteFile(base, []byte("base weights"), 0o600); err != nil {
		t.Fatal(err)
	}
	baseDigest, err := fileSHA256(base)
	if err != nil {
		t.Fatal(err)
	}
	plan := model.MultiNodePlan{RunID: "run-7", External: &model.ExternalNodePlan{
		CheckpointDirectory: local,
		Checkpoint:          &trainerapp.CheckpointReference{Path: "step-2/manifest.json"},
		Begin:               trainerapp.Begin{Initialization: &training.WorkerInitialization{Path: base, Artifact: training.Artifact{Path: "base.safetensors", SHA256: baseDigest, Bytes: 12}}},
	}}
	if err := session.prepareExternalFiles(&plan); err != nil {
		t.Fatal(err)
	}
	checkpoints := filepath.Join(session.remoteRoot, "external-checkpoints", "run-7")
	if plan.External.CheckpointDirectory != checkpoints {
		t.Fatalf("secondary checkpoint directory = %q, want staged %q", plan.External.CheckpointDirectory, checkpoints)
	}
	for name, content := range files {
		_, err := os.ReadFile(filepath.Join(checkpoints, name))
		if strings.HasPrefix(name, "step-1/") {
			if !os.IsNotExist(err) {
				t.Fatalf("staged an unselected checkpoint %s: %v", name, err)
			}
			continue
		}
		assertFileSHA256(t, filepath.Join(checkpoints, name), application.Digest([]byte(content)))
	}
	initialization := filepath.Join(session.remoteRoot, "external-initialization", "run-7", "base.safetensors")
	if plan.External.Begin.Initialization.Path != initialization {
		t.Fatalf("secondary initialization path = %q", plan.External.Begin.Initialization.Path)
	}
	assertFileSHA256(t, initialization, baseDigest)

	if err := os.Symlink(base, filepath.Join(local, "step-2", "link")); err != nil {
		t.Fatal(err)
	}
	plan.External.CheckpointDirectory = local
	if err := session.prepareExternalFiles(&plan); err == nil || err.Error() != "checkpoint staging requires regular files" {
		t.Fatalf("symlinked checkpoint member: %v", err)
	}
}

func TestExternalHostLaunchReportUsesClusterWorld(t *testing.T) {
	compose, _ := externalCLIFixture(t, "distributed")
	loaded, _, err := model.LoadCompose(compose)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := json.Marshal(loaded)
	if err != nil {
		t.Fatal(err)
	}
	command := &cobra.Command{Use: "train-worker"}
	command.Flags().String("external-compose-json", string(raw), "")
	command.Flags().String("application-python", os.Getenv("WALDO_APPLICATION_PYTHON"), "")
	host := training.TorchTitanHost{Accelerators: []training.Accelerator{{Model: "a"}, {Model: "b"}}}
	report, err := externalHostLaunchReport(Context{Command: command, Execution: context.Background()}, host, training.Cluster{Nodes: 2, NodeRank: 1, Rendezvous: "10.0.0.1:29500", Interface: "eth9"})
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Accelerators) != 2 || len(report.Launches) != 2 {
		t.Fatalf("report = %+v", report)
	}
	var trainer training.ExternalLaunch
	for _, launch := range report.Launches {
		if launch.Launcher == "torchrun" {
			trainer = launch
		}
	}
	for _, want := range []string{"--nproc-per-node=2", "--nnodes=2", "--node-rank=1", "--master-addr=10.0.0.1", "--master-port=29500"} {
		if !slices.Contains(trainer.Argv, want) {
			t.Fatalf("torchrun evidence lacks %s: %q", want, trainer.Argv)
		}
	}
	if trainer.Environment["NCCL_SOCKET_IFNAME"] != "eth9" || trainer.Environment["NCCL_IB_DISABLE"] != "1" {
		t.Fatalf("torchrun evidence lacks the shared NCCL policy: %v", trainer.Environment)
	}
	check := training.ExternalExecution{Profile: "distributed", Batch: training.ExternalBatch{MicroBatchSequences: 1, AccumulationSteps: 1}, Launches: report.Launches}
	if err := check.Validate(1, 1); err != nil {
		t.Fatalf("report evidence is not publishable: %v", err)
	}
	// The primary accepts exactly this report from node rank 1.
	encoded, err := json.Marshal(report)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	response, wrapper := filepath.Join(dir, "report.json"), filepath.Join(dir, "wrapper")
	if err = os.WriteFile(response, encoded, 0600); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(wrapper, []byte("#!/bin/sh\ncat "+shellQuote(response)+"\n"), 0700); err != nil {
		t.Fatal(err)
	}
	s := hostfileSession{ctx: context.Background(), externalCompose: string(raw), hostfile: trainingHostfile{Wrapper: wrapper}, cluster: training.Cluster{Nodes: 2}}
	if _, err = s.probeHost("gpu-1", 1); err != nil {
		t.Fatal(err)
	}
}

func TestExternalHostfileTrainingBypassesTorchTitanBackendCheck(t *testing.T) {
	compose, _ := externalCLIFixture(t)
	var stdout, stderr bytes.Buffer
	code := Run([]string{"model", "train", "fixture", compose, "--hostfile", filepath.Join(t.TempDir(), "missing-hostfile")}, &stdout, &stderr)
	if code == 0 || strings.Contains(stderr.String(), "--hostfile requires TorchTitan") || !strings.Contains(stderr.String(), "missing-hostfile") {
		t.Fatalf("external hostfile training with model.backend=fake: %d %s", code, stderr.String())
	}
}

// model continue must reuse the launch topology recorded in the run BOM, not
// the single-process default, or the resumed attempt no longer matches its
// checkpoints.
func TestExternalContinueKeepsRecordedDistributedWorld(t *testing.T) {
	compose, models := externalCLIFixture(t, "distributed")
	command, args, err := parseCobraCommand(t, []string{"model", "train"}, []string{"fixture", compose, "--launch-profile", "distributed", "--processes-per-node", "2"})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	command.Execution = ctx
	command.Progress = func(p model.Progress) {
		if p.Training != nil && p.Training.Kind == "checkpoint" {
			cancel()
		}
	}
	var stdout, stderr bytes.Buffer
	if err = runModelTrain(command, args, &stdout, &stderr); err == nil {
		t.Fatal("expected interruption")
	}
	continued, args, err := parseCobraCommand(t, []string{"model", "continue"}, []string{"fixture"})
	if err != nil {
		t.Fatal(err)
	}
	b := model.Builder{Root: models}
	if err = configureExternalLaunch(continued, &b, training.Cluster{}); err != nil {
		t.Fatal(err)
	}
	if want := (applaunch.World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}); b.External.Profile != "distributed" || b.External.World != want {
		t.Fatalf("continue launch = %q %+v, want distributed %+v", b.External.Profile, b.External.World, want)
	}
	stdout.Reset()
	stderr.Reset()
	if code := Run(append([]string{"model", "continue"}, args...), &stdout, &stderr); code != 0 {
		t.Fatalf("continue: %d %s", code, stderr.String())
	}
	completed, err := model.Inspect(models, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if len(completed.Runs) != 1 || len(completed.Runs[0].Attempts) != 2 || completed.Runs[0].State != model.RunComplete || completed.RunBOMs[0].Execution.WorldSize != 2 {
		t.Fatalf("continued run: %+v", completed.Runs)
	}
}

// A hostfile secondary must launch and hand its trainer its own node rank from
// the cluster, not the primary's rank carried in the published begin frame.
func TestExternalSecondaryPlanTrainsWithClusterNodeRank(t *testing.T) {
	compose, _ := externalCLIFixture(t, "distributed")
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	rendezvous := listener.Addr().String()
	command, args, err := parseCobraCommand(t, []string{"model", "train"}, []string{"fixture", compose})
	if err != nil {
		t.Fatal(err)
	}
	stop := errors.New("stop after secondary")
	trained := false
	scratch := t.TempDir()
	handoff := model.MultiNodeHandoff{Nodes: 2, Publish: func(plan model.MultiNodePlan) error {
		if plan.External == nil || plan.External.Begin.World.NodeRank != 0 {
			t.Fatalf("primary published %+v", plan.External)
		}
		cache, err := lookaside.DefaultCache()
		if err != nil {
			t.Fatal(err)
		}
		var ready bytes.Buffer
		secondary := training.Cluster{Nodes: 2, NodeRank: 1, WorldSize: 2, Rendezvous: rendezvous, Interface: "lo"}
		if err = runExternalSecondaryPlan(Context{Execution: context.Background()}, secondary, plan, cache, scratch, &ready, io.Discard); err != nil {
			t.Fatalf("secondary: %v", err)
		}
		if !strings.Contains(ready.String(), hostfileStageReadyKind) {
			t.Fatalf("secondary never acknowledged its stage: %q", ready.String())
		}
		raw, err := os.ReadFile(filepath.Join(scratch, "observed.json"))
		if err != nil {
			t.Fatal(err)
		}
		var seen struct {
			World   applaunch.World `json:"world"`
			Records int             `json:"records"`
		}
		if err = json.Unmarshal(raw, &seen); err != nil {
			t.Fatal(err)
		}
		host, port, _ := net.SplitHostPort(rendezvous)
		if seen.World.NodeRank != 1 || seen.World.Nodes != 2 || seen.World.WorldSize != 2 || seen.World.MasterAddress != host || fmt.Sprint(seen.World.MasterPort) != port {
			t.Fatalf("secondary trainer world = %+v", seen.World)
		}
		// Node rank 1 of 2 receives every second sequence of the two steps.
		if seen.Records != 2 {
			t.Fatalf("secondary trainer received %d sequences", seen.Records)
		}
		trained = true
		return stop
	}}
	var stdout, stderr bytes.Buffer
	primary := training.Cluster{Nodes: 2, NodeRank: 0, WorldSize: 2, Rendezvous: rendezvous, Interface: "lo"}
	if err = runModelTrainWithCluster(command, args, primary, &handoff, &stdout, &stderr); !errors.Is(err, stop) {
		t.Fatalf("primary: %v; %s", err, stderr.String())
	}
	if !trained {
		t.Fatal("secondary never trained")
	}
}
