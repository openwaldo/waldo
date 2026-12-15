// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/model/trainerapp"
	"github.com/openwaldo/waldo/internal/training"
)

func distributedFixture(t *testing.T, gpu bool) (Builder, Compose, PreparedStage) {
	t.Helper()
	b, c, p := externalLifecycleFixture(t)
	resolve := b.External.ResolveSource
	src, err := resolve(context.Background(), "", application.Source{}, "", "")
	if err != nil {
		t.Fatal(err)
	}
	if err = os.Chmod(src.Directory, 0755); err != nil {
		t.Fatal(err)
	}
	code, err := os.ReadFile(filepath.Join(src.Directory, "app.py"))
	if err != nil {
		t.Fatal(err)
	}
	code = []byte(strings.Replace(string(code), "micro_batch_sequences=request['data']['batch_size'], accumulation_steps=1, world_size=1", "micro_batch_sequences=request['data']['batch_size']//request['world']['world_size'], accumulation_steps=1, world_size=request['world']['world_size']", 1))
	if gpu {
		ensure := b.External.EnsureEnvironment
		b.External.EnsureEnvironment = func(ctx context.Context, source application.ResolvedSource, name, python, cache string) (pythonenv.Result, error) {
			result, err := ensure(ctx, source, name, python, cache)
			result.Run.CachePath = filepath.Dir(filepath.Dir(os.Getenv("WALDO_APPLICATION_PYTHON")))
			return result, err
		}
		code, err = os.ReadFile("testdata/distributed.py")
		if err != nil {
			t.Fatal(err)
		}
	} else {
		// Exercise Go launch/lifecycle contracts without requiring PyTorch. The GPU
		// qualification below exercises the actual torchrun launcher and collectives.
		dir := filepath.Join(src.Directory, "torch", "distributed")
		if err = os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		for _, name := range []string{"torch/__init__.py", "torch/distributed/__init__.py"} {
			if err = os.WriteFile(filepath.Join(src.Directory, name), nil, 0444); err != nil {
				t.Fatal(err)
			}
		}
		stub := "import runpy,sys\ni=sys.argv.index('-m')\nmodule=sys.argv[i+1]\nsys.argv=[module]+sys.argv[i+2:]\nrunpy.run_module(module,run_name='__main__')\n"
		if err = os.WriteFile(filepath.Join(dir, "run.py"), []byte(stub), 0444); err != nil {
			t.Fatal(err)
		}
	}
	if err = os.Remove(filepath.Join(src.Directory, "app.py")); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(src.Directory, "app.py"), code, 0444); err != nil {
		t.Fatal(err)
	}
	if err = os.Chmod(src.Directory, 0555); err != nil {
		t.Fatal(err)
	}
	src.Manifest.LaunchProfiles = []string{"single-process", "distributed"}
	b.External.ResolveSource = func(context.Context, string, application.Source, string, string) (application.ResolvedSource, error) {
		return src, nil
	}
	b.External.Profile = "distributed"
	b.External.World = applaunch.World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}
	return b, c, p
}
func TestExternalDistributedLifecycle(t *testing.T) {
	b, c, p := distributedFixture(t, false)
	checkExternalResume(t, b, c, p)
	trained, err := Inspect(b.Root, "control")
	if err != nil {
		t.Fatal(err)
	}
	e := trained.RunBOMs[0].Execution
	if e.Nodes != 1 || e.WorldSize != 2 || e.External.Profile != "distributed" || e.External.Launcher != "torchrun" {
		t.Fatalf("execution: %+v", e)
	}
	found := false
	for _, launch := range e.External.Launches {
		if launch.Launcher == "torchrun" {
			found = true
			if launch.Environment["NCCL_IB_DISABLE"] != "1" {
				t.Fatal(launch)
			}
		}
	}
	if !found {
		t.Fatal("missing torchrun evidence")
	}
	// World shape belongs only to execution, not the portable plan.
	single := b
	single.Root = t.TempDir()
	single.External.Profile = "single-process"
	single.External.World = applaunch.World{}
	control, err := single.Compose(context.Background(), "control", c, []PreparedStage{p})
	if err != nil {
		t.Fatal(err)
	}
	if trained.Model.ID != control.Model.ID {
		t.Fatal("world size changed plan identity")
	}
}
func TestExternalDistributedGPU(t *testing.T) {
	if os.Getenv("WALDO_EXTERNAL_GPU_TEST") != "1" {
		t.Skip("set WALDO_EXTERNAL_GPU_TEST=1 with two CUDA GPUs and WALDO_APPLICATION_PYTHON")
	}
	b, c, p := distributedFixture(t, true)
	host, err := b.InspectExternalHost(context.Background(), c, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(host.Accelerators) != 2 {
		t.Fatalf("host check saw %d GPUs", len(host.Accelerators))
	}
	if _, err := b.Compose(context.Background(), "initial", c, []PreparedStage{p}); err != nil {
		t.Fatal(err)
	}
	checkExternalResume(t, b, c, p)
	result, err := Inspect(b.Root, "control")
	if err != nil {
		t.Fatal(err)
	}
	if result.RunBOMs[0].Execution.WorldSize != 2 {
		t.Fatal("expected two ranks")
	}
	t.Log("two-GPU torchrun training and interrupted/resumed weights match uninterrupted control")
}
func TestExternalBeginHandoffRoundTrip(t *testing.T) {
	b := trainerapp.Begin{Parameters: map[string]any{"rate": 0.1}, World: applaunch.World{Nodes: 2, WorldSize: 4, ProcessesPerNode: 2}}
	raw, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	var out trainerapp.Begin
	if err = json.Unmarshal(raw, &out); err != nil {
		t.Fatal(err)
	}
	if !sameExternalJSON(b, out) {
		t.Fatal("begin handoff changed parameters")
	}
}

func TestExternalSecondaryVerifiesPinsBeforeAcknowledging(t *testing.T) {
	b, c, p := distributedFixture(t, false)
	b.External.World = applaunch.World{Nodes: 2, ProcessesPerNode: 1, WorldSize: 2, MasterAddress: "127.0.0.1", MasterPort: 29500}
	b.External.NCCLInterface = "lo"
	acknowledged := false
	stop := fmt.Errorf("stop after readiness")
	b.MultiNode.Publish = func(plan MultiNodePlan) error {
		if plan.Kind != ExternalMultiNodePlanKind || plan.External == nil {
			t.Fatal("missing external marker")
		}
		raw, err := json.Marshal(plan)
		if err != nil {
			t.Fatal(err)
		}
		var received MultiNodePlan
		if err = json.Unmarshal(raw, &received); err != nil {
			t.Fatal(err)
		}
		secondary := b
		secondary.External.World.NodeRank = 1
		scratch := t.TempDir()
		if err = secondary.RunExternalSecondary(context.Background(), *received.External, p.Inputs, scratch, func() error { acknowledged = true; return stop }); err != stop {
			t.Fatalf("secondary readiness: %v", err)
		}
		received.External.Begin.Initialization = &training.WorkerInitialization{SourceID: "unrelated"}
		if err = secondary.RunExternalSecondary(context.Background(), *received.External, p.Inputs, scratch, func() error { t.Fatal("acknowledged unpinned initialization"); return nil }); err == nil {
			t.Fatal("accepted unpinned initialization")
		}
		received.External.Begin.Initialization = nil
		received.External.BOM.CorpusBOMSHA256 = strings.Repeat("f", 64)
		if err = secondary.RunExternalSecondary(context.Background(), *received.External, p.Inputs, scratch, func() error { t.Fatal("acknowledged tampered run BOM"); return nil }); err == nil {
			t.Fatal("accepted tampered pins")
		}
		return stop
	}
	if _, err := b.Compose(context.Background(), "multi", c, []PreparedStage{p}); !errors.Is(err, stop) {
		t.Fatalf("publish: %v", err)
	}
	if !acknowledged {
		t.Fatal("secondary never ready")
	}
}
