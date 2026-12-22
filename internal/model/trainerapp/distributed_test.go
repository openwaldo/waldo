// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package trainerapp

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/training"
)

func TestDistributedLaunchSharesNCCLPolicy(t *testing.T) {
	_, r := setup(t, "ok")
	r.Source.Manifest.LaunchProfiles = append(r.Source.Manifest.LaunchProfiles, "distributed")
	r.Profile, r.Command = "distributed", "train"
	r.World = applaunch.World{Nodes: 2, NodeRank: 1, ProcessesPerNode: 2, WorldSize: 4, MasterAddress: "127.0.0.1", MasterPort: 29500}
	r.NCCLInterface, r.NCCLHCA, r.NCCLGDRLevel = "eth0", "mlx5_0", "phb"
	t.Setenv("NCCL_MIN_NCHANNELS", "99")
	t.Setenv("NCCL_MAX_NCHANNELS", "1")
	t.Setenv("AWS_SECRET_ACCESS_KEY", "sentinel")
	t.Setenv("PYTHONPATH", "/untrusted")
	e, err := applaunch.Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	env := map[string]string{}
	for _, entry := range e.Environment {
		k, v, _ := strings.Cut(entry, "=")
		env[k] = v
	}
	for k, v := range map[string]string{"NCCL_IB_DISABLE": "0", "NCCL_IB_HCA": "mlx5_0", "NCCL_DMABUF_ENABLE": "1", "NCCL_NET_GDR_LEVEL": "PHB", "NCCL_MIN_NCHANNELS": "8", "PYTHONDONTWRITEBYTECODE": "1"} {
		if env[k] != v {
			t.Fatalf("%s=%q want %q", k, env[k], v)
		}
	}
	for _, k := range []string{"NCCL_MAX_NCHANNELS", "AWS_SECRET_ACCESS_KEY", "PYTHONPATH"} {
		if _, ok := env[k]; ok {
			t.Fatalf("inherited %s", k)
		}
	}
	args := strings.Join(e.Argv, " ")
	for _, part := range []string{"-E -s -B -m torch.distributed.run", "--node-rank=1", "--nnodes=2", "--nproc-per-node=2", "--master-port=29500", "-m app train"} {
		if !strings.Contains(args, part) {
			t.Fatalf("argv missing %s: %s", part, args)
		}
	}
	r.NCCLGDRLevel = "auto"
	e, err = applaunch.Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range e.Environment {
		if strings.HasPrefix(v, "NCCL_NET_GDR_LEVEL=") {
			t.Fatal("auto must delegate to NCCL")
		}
	}
}

func TestExternalHostCheckUsesLaunchIsolation(t *testing.T) {
	_, r := setup(t, "ok")
	r.Command = "resolve"
	t.Setenv("AWS_SECRET_ACCESS_KEY", "sentinel")
	t.Setenv("PYTHONPATH", "/untrusted")
	e, err := applaunch.Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	// A stand-in interpreter proves the actual exec inherits only this allowlist
	// and runs from the verified checkout, including the readiness path (M2).
	path := filepath.Join(t.TempDir(), "python")
	script := `#!/bin/sh
[ -z "${AWS_SECRET_ACCESS_KEY+x}" ] || exit 41
[ -z "${PYTHONPATH+x}" ] || exit 42
[ "$1 $2 $3 $4" = '-E -s -B -c' ] || exit 43
[ "$WALDO_PROTOCOL" = 1 ] || exit 44
[ -f app.py ] || exit 45
printf '%s\n' '{"python_version":"3.12.0","torch_version":"2.10.0","devices":[{"manufacturer":"NVIDIA","model":"fixture","memory_bytes":1}]}'
`
	if err = os.WriteFile(path, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	host, err := training.InspectExternalDistributedHost(context.Background(), path, e.Directory, e.Environment)
	if err != nil {
		t.Fatal(err)
	}
	if len(host.Accelerators) != 1 {
		t.Fatal(host)
	}
	if _, err = training.InspectExternalDistributedHost(context.Background(), path, e.Directory, nil); err == nil {
		t.Fatal("nil environment accepted")
	}
}

func TestExternalHostCheckCleansUpDescendants(t *testing.T) {
	path := filepath.Join(t.TempDir(), "python")
	script := `#!/bin/sh
/bin/sleep 60 &
printf '%s' "$!" > child.pid
printf '%s\n' '{"python_version":"3.12.0","torch_version":"2.10.0","devices":[{"manufacturer":"NVIDIA","model":"fixture","memory_bytes":1}]}'
`
	if err := os.WriteFile(path, []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	start := time.Now()
	_, err := training.InspectExternalDistributedHost(ctx, path, filepath.Dir(path), []string{"LANG=C"})
	if err != nil {
		t.Fatal(err)
	}
	if time.Since(start) >= 2*time.Second {
		t.Fatal("host check waited for descendant")
	}
	pid, err := os.ReadFile(filepath.Join(filepath.Dir(path), "child.pid"))
	if err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(time.Second); ; time.Sleep(10 * time.Millisecond) {
		stat, err := os.ReadFile("/proc/" + string(pid) + "/stat")
		if os.IsNotExist(err) {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		fields := strings.Fields(string(stat[strings.LastIndexByte(string(stat), ')')+1:]))
		if len(fields) > 0 && fields[0] == "Z" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("child %s survived", pid)
		}
	}
}
