// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package training

import (
	"context"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// upstreamTorchTitanEnvironment is TorchTitan.environment as of upstream
// c07ed8a, before the NCCL policy was shared with external launches. It is an
// oracle: native launches must remain byte-for-byte identical (ADR 0094).
func upstreamTorchTitanEnvironment(backend TorchTitan) ([]string, error) {
	environment := append(os.Environ(), "PYTHONUNBUFFERED=1")
	gdrLevel := strings.ToLower(strings.TrimSpace(backend.GDRLevel))
	switch gdrLevel {
	case "", "auto", "loc", "pix", "pxb", "phb", "sys":
	default:
		return nil, fmt.Errorf("NCCL GPUDirect topology level must be auto, loc, pix, pxb, phb, or sys")
	}
	interfaceName := backend.Interface
	if interfaceName == "" && backend.Nodes > 1 {
		var err error
		interfaceName, err = selectRendezvousInterface(backend.Rendezvous)
		if err != nil {
			return nil, fmt.Errorf("select NCCL interface for rendezvous %s: %w", backend.Rendezvous, err)
		}
	}
	if interfaceName != "" {
		environment = withEnvironmentSettings(environment, "NCCL_SOCKET_IFNAME="+interfaceName)
	}
	environment = withoutEnvironmentSettings(environment, "NCCL_IB_HCA", "NCCL_IB_DISABLE", "NCCL_DMABUF_ENABLE", "NCCL_NET_GDR_LEVEL", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS")
	if backend.HCA != "" {
		level := gdrLevel
		if level == "" {
			level = "sys"
		}
		environment = withEnvironmentSettings(environment, "NCCL_IB_HCA="+backend.HCA, "NCCL_IB_DISABLE=0", "NCCL_DMABUF_ENABLE=1")
		if backend.Nodes > 1 {
			environment = withEnvironmentSettings(environment, "NCCL_MIN_NCHANNELS=8")
		}
		if level != "auto" {
			environment = withEnvironmentSettings(environment, "NCCL_NET_GDR_LEVEL="+strings.ToUpper(level))
		}
	} else {
		if strings.TrimSpace(backend.GDRLevel) != "" {
			return nil, fmt.Errorf("model.nccl.gdr-level requires model.nccl.hca; GPUDirect RDMA cannot be requested without an RDMA device")
		}
		environment = withEnvironmentSettings(environment, "NCCL_IB_DISABLE=1")
	}
	return environment, nil
}

func TestNativeNCCLEnvironmentMatchesUpstream(t *testing.T) {
	for name, value := range map[string]string{"NCCL_IB_HCA": "inherited", "NCCL_IB_DISABLE": "0", "NCCL_DMABUF_ENABLE": "1", "NCCL_NET_GDR_LEVEL": "LOC", "NCCL_MIN_NCHANNELS": "16", "NCCL_MAX_NCHANNELS": "2", "NCCL_SOCKET_IFNAME": "inherited0", "PYTHONUNBUFFERED": "0"} {
		t.Setenv(name, value)
	}
	previous := selectRendezvousInterface
	selectRendezvousInterface = func(address string) (string, error) {
		if address == "unroutable:1" {
			return "", fmt.Errorf("no route")
		}
		return "route-" + address, nil
	}
	defer func() { selectRendezvousInterface = previous }()
	cases := 0
	for _, nodes := range []int{1, 2, 4} {
		for _, rendezvous := range []string{"primary:29500", "unroutable:1"} {
			for _, networkInterface := range []string{"", "eth9"} {
				for _, hca := range []string{"", "mlx5_4"} {
					for _, level := range []string{"", "auto", "AUTO", "loc", "pix", "pxb", "phb", "sys", " Sys ", "SYS", "nvl", "invalid"} {
						backend := TorchTitan{Nodes: nodes, Rendezvous: rendezvous, Interface: networkInterface, HCA: hca, GDRLevel: level}
						want, wantErr := upstreamTorchTitanEnvironment(backend)
						got, err := backend.environment()
						if fmt.Sprint(err) != fmt.Sprint(wantErr) || !slices.Equal(got, want) {
							t.Fatalf("%+v: native environment changed\n got %q, %v\nwant %q, %v", backend, got, err, want, wantErr)
						}
						cases++
					}
				}
			}
		}
	}
	if cases != 3*2*2*2*12 {
		t.Fatal(cases)
	}
}

func TestNCCLEnvironmentDoesNotModifyItsInput(t *testing.T) {
	input := []string{"NCCL_SOCKET_IFNAME=inherited0", "NCCL_IB_HCA=inherited", "NCCL_MAX_NCHANNELS=2", "HOME=/scratch", "NCCL_MIN_NCHANNELS=16", "PATH=/env/bin"}
	original := slices.Clone(input)
	got, err := NCCLEnvironment(input, 2, "primary:29500", "eth9", "mlx5_4", "")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(input, original) {
		t.Fatalf("caller's allowlist was modified: %q", input)
	}
	want := []string{"HOME=/scratch", "PATH=/env/bin", "NCCL_SOCKET_IFNAME=eth9", "NCCL_IB_HCA=mlx5_4", "NCCL_IB_DISABLE=0", "NCCL_DMABUF_ENABLE=1", "NCCL_MIN_NCHANNELS=8", "NCCL_NET_GDR_LEVEL=SYS"}
	if !slices.Equal(got, want) {
		t.Fatalf("external NCCL environment = %q, want %q", got, want)
	}
	// The shared helper must not inject host environment: only the caller's
	// allowlist plus the policy.
	t.Setenv("AWS_SECRET_ACCESS_KEY", "sentinel")
	if got, err = NCCLEnvironment([]string{"HOME=/scratch"}, 1, ":0", "", "", ""); err != nil || !slices.Equal(got, []string{"HOME=/scratch", "NCCL_IB_DISABLE=1"}) {
		t.Fatalf("single-node external NCCL environment = %q, %v", got, err)
	}
}

const externalProbeStandIn = `#!/bin/sh
[ "$1 $2 $3 $4" = '-E -s -B -c' ] || exit 43
case "$5" in *"import torchtitan"*|*"from torchtitan"*|*'version("torchtitan")'*) exit 44;; esac
case "$5" in *"torch.distributed.is_nccl_available()"*) ;; *) exit 45;; esac
/bin/cat "$PROBE_RESPONSE"
`

func writeProbeStandIn(t *testing.T, response string) (string, string, []string) {
	t.Helper()
	dir := t.TempDir()
	python := filepath.Join(dir, "python")
	if err := os.WriteFile(python, []byte(externalProbeStandIn), 0755); err != nil {
		t.Fatal(err)
	}
	responsePath := filepath.Join(dir, "response.json")
	if err := os.WriteFile(responsePath, []byte(response), 0600); err != nil {
		t.Fatal(err)
	}
	return python, dir, []string{"PROBE_RESPONSE=" + responsePath}
}

func TestExternalDistributedHostReportsNativeHostFacts(t *testing.T) {
	python, dir, environment := writeProbeStandIn(t, `{"python_version":"3.12.3","torch_version":"2.10.0","torchtitan_version":"ignored","devices":[{"manufacturer":"NVIDIA","model":"GB10","memory_bytes":7},{"manufacturer":"NVIDIA","model":"GB10","memory_bytes":7}],"memlock_soft_bytes":-1,"network_interfaces":[{"name":"enp1","state":"up","has_address":true}],"rdma_devices":[{"name":"mlx5_0","active":true}],"local_interconnect":"nvlink"}`)
	host, err := InspectExternalDistributedHost(context.Background(), python, dir, environment)
	if err != nil {
		t.Fatal(err)
	}
	want := TorchTitanHost{Python: python, PythonVersion: "3.12.3", TorchVersion: "2.10.0", TorchTitanVersion: "external", Accelerators: []Accelerator{{Manufacturer: "NVIDIA", Model: "GB10", MemoryBytes: 7}, {Manufacturer: "NVIDIA", Model: "GB10", MemoryBytes: 7}}, MemlockSoftBytes: -1, NetworkInterfaces: []HostInterface{{Name: "enp1", State: "up", HasAddress: true}}, RDMADevices: []RDMADevice{{Name: "mlx5_0", Active: true}}, LocalInterconnect: "nvlink"}
	if fmt.Sprintf("%+v", host) != fmt.Sprintf("%+v", want) {
		t.Fatalf("host = %+v\nwant %+v", host, want)
	}
}

func TestExternalDistributedHostRefusals(t *testing.T) {
	complete := `{"python_version":"3.12.3","torch_version":"2.10.0","devices":[{"manufacturer":"NVIDIA","model":"GB10","memory_bytes":7}]}`
	python, dir, environment := writeProbeStandIn(t, complete)
	for _, tc := range []struct {
		name                    string
		python, dir             string
		environment             []string
		response, wantSubstring string
	}{
		{"relative python", "python", dir, environment, "", "requires explicit paths and environment"},
		{"relative directory", python, ".", environment, "", "requires explicit paths and environment"},
		{"nil environment", python, dir, nil, "", "requires explicit paths and environment"},
		{"missing python version", python, dir, environment, `{"torch_version":"2.10.0","devices":[{}]}`, "incomplete external host probe"},
		{"missing torch version", python, dir, environment, `{"python_version":"3.12.3","devices":[{}]}`, "incomplete external host probe"},
		{"no devices", python, dir, environment, `{"python_version":"3.12.3","torch_version":"2.10.0","devices":[]}`, "incomplete external host probe"},
		{"not json", python, dir, environment, `CUDA unavailable`, "invalid character"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.response != "" {
				if err := os.WriteFile(filepath.Join(dir, "response.json"), []byte(tc.response), 0600); err != nil {
					t.Fatal(err)
				}
				defer os.WriteFile(filepath.Join(dir, "response.json"), []byte(complete), 0600)
			}
			if _, err := InspectExternalDistributedHost(context.Background(), tc.python, tc.dir, tc.environment); err == nil || !strings.Contains(err.Error(), tc.wantSubstring) {
				t.Fatalf("error = %v, want %q", err, tc.wantSubstring)
			}
		})
	}
}

// Run BOM launch evidence may carry the shared NCCL policy, but only values
// that policy can produce.
func TestExternalLaunchEvidenceAcceptsOnlyPolicyValues(t *testing.T) {
	policy, err := NCCLEnvironment([]string{"WALDO_PROTOCOL=1", "LANG=C.UTF-8", "LC_ALL=C.UTF-8", "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1", "CUDA_VISIBLE_DEVICES=0,1", "CUBLAS_WORKSPACE_CONFIG=:4096:8"}, 2, "primary:29500", "eth9", "mlx5_4", "phb")
	if err != nil {
		t.Fatal(err)
	}
	environment := map[string]string{"HOME": "$HOME", "PATH": "$ENV/bin"}
	for _, entry := range policy {
		key, value, _ := strings.Cut(entry, "=")
		environment[key] = value
	}
	launch := ExternalLaunch{Profile: "distributed", Launcher: "torchrun", Directory: "$SOURCE", Argv: []string{"$ENV/bin/python", "-E", "-s", "-B", "-m", "torch.distributed.run", "--nnodes=2", "--master-addr=primary", "--master-port=29500"}, Environment: environment}
	valid := ExternalExecution{Profile: "distributed", Batch: ExternalBatch{MicroBatchSequences: 1, AccumulationSteps: 2}, Launches: []ExternalLaunch{launch}}
	if err := valid.Validate(2, 4); err != nil {
		t.Fatalf("shared NCCL policy is not publishable: %v", err)
	}
	for key, tc := range map[string]struct{ value, want string }{
		"NCCL_MIN_NCHANNELS":      {"16", "invalid NCCL channel policy"},
		"NCCL_MAX_NCHANNELS":      {"8", `external launch environment key "NCCL_MAX_NCHANNELS" is not publishable`},
		"NCCL_NET_GDR_LEVEL":      {"phb", "invalid NCCL GDR level"},
		"NCCL_IB_DISABLE":         {"yes", "invalid NCCL boolean"},
		"NCCL_DMABUF_ENABLE":      {"2", "invalid NCCL boolean"},
		"NCCL_SOCKET_IFNAME":      {"eth9 --x", "invalid NCCL device selection"},
		"NCCL_IB_HCA":             {"", "invalid NCCL device selection"},
		"HOME":                    {"/home/operator", "external launch HOME must be logical"},
		"PATH":                    {"/usr/bin", "external launch PATH must be logical"},
		"WALDO_PROTOCOL":          {"2", "invalid external protocol environment"},
		"LC_ALL":                  {"en_US.UTF-8", "invalid external locale environment"},
		"CUDA_VISIBLE_DEVICES":    {"0;1", "invalid CUDA device selection"},
		"CUBLAS_WORKSPACE_CONFIG": {":1:1", "invalid CUBLAS configuration"},
		"PYTHONDONTWRITEBYTECODE": {"0", "invalid external Python environment policy"},
		"PYTHONUNBUFFERED":        {"1", `external launch environment key "PYTHONUNBUFFERED" is not publishable`},
	} {
		changed := valid
		changed.Launches = []ExternalLaunch{launch}
		changed.Launches[0].Environment = maps.Clone(environment)
		changed.Launches[0].Environment[key] = tc.value
		if err := changed.Validate(2, 4); err == nil || err.Error() != tc.want {
			t.Fatalf("%s=%q: error = %v, want %q", key, tc.value, err, tc.want)
		}
	}
	for _, tc := range []struct {
		mutate func(*ExternalExecution)
		want   string
	}{
		{func(e *ExternalExecution) { e.Launches[0].Directory = "/home/operator/source" }, "external launch cwd must use $SOURCE"},
		{func(e *ExternalExecution) { e.Profile = "mpi" }, "unsupported external launch profile"},
		{func(e *ExternalExecution) { e.Batch.AccumulationSteps = 1 }, "external batch decomposition does not match batch_size"},
	} {
		changed := valid
		changed.Launches = []ExternalLaunch{launch}
		tc.mutate(&changed)
		if err := changed.Validate(2, 4); err == nil || err.Error() != tc.want {
			t.Fatalf("error = %v, want %q", err, tc.want)
		}
	}
}
