// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package applaunch

import (
	"context"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/model/pythonenv"
	"github.com/openwaldo/waldo/internal/training"
)

// standIn replaces the pinned interpreter. It reports the exec-time
// environment (from /proc, unaffected by the shell), argv and cwd on stdout,
// and writes a diagnostic to stderr.
const standIn = `#!/bin/sh
printf 'cwd=%s\n' "$(pwd -P)"
for a in "$@"; do printf 'arg=%s\n' "$a"; done
/usr/bin/tr '\000' '\n' < /proc/$$/environ | while IFS= read -r line; do printf 'env=%s\n' "$line"; done
printf 'diagnostic\n' >&2
`

type launchFixture struct {
	request Request
	source  string
	python  string
	scratch string
}

func newLaunchFixture(t *testing.T, interpreter string) launchFixture {
	t.Helper()
	root := t.TempDir()
	source := filepath.Join(root, "source")
	env := filepath.Join(root, "env")
	scratch := filepath.Join(root, "scratch")
	for _, dir := range []string{source, filepath.Join(env, "bin"), scratch} {
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
	}
	python := filepath.Join(env, "bin", "python")
	if err := os.WriteFile(python, []byte(interpreter), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "pylock.toml"), []byte("fixture lock"), 0444); err != nil {
		t.Fatal(err)
	}
	manifest := application.Manifest{Kind: "waldo-trainer", Schema: 1, Protocol: 1, Name: "test", Entrypoint: application.Entrypoint{Module: "app"}, Commands: application.Commands{Evaluate: "evaluate", Resolve: "resolve", Train: "train"}, LaunchProfiles: []string{"single-process", "distributed"}, Objectives: []string{"causal-language-modeling"}, Output: "safetensors", Schemas: application.Schemas{Architecture: "architecture.json", Parameters: "parameters.json"}, Environments: map[string]application.Environment{"cpu": {Kind: "python-lock", Lock: "pylock.toml", Python: "3.12.3"}}}
	return launchFixture{
		request: Request{Source: application.ResolvedSource{Directory: source, Manifest: manifest}, Environment: pythonenv.Result{Identity: pythonenv.Identity{Name: "cpu", Kind: "python-lock", InterpreterVersion: "3.12.3", LockSHA256: application.Digest([]byte("fixture lock"))}, Run: pythonenv.RunEvidence{CachePath: env}}, Command: "resolve", Scratch: scratch},
		source:  source, python: python, scratch: scratch,
	}
}

func tokenizerManifest() application.Manifest {
	return application.Manifest{Kind: "waldo-tokenizer", Schema: 1, Protocol: 1, Name: "tok", Tokenizer: &application.TokenizerFacts{Name: "fixture", VocabularySize: 259, SpecialTokens: map[string]int{"pad": 0, "bos": 1, "eos": 2}, Deterministic: true}, Entrypoint: application.Entrypoint{Module: "tok"}, Commands: application.Commands{Serve: "serve"}, Schemas: application.Schemas{Configuration: "configuration.json"}, Environments: map[string]application.Environment{"cpu": {Kind: "python-lock", Lock: "pylock.toml", Python: "3.12.3"}}}
}

func clearHostLaunchEnvironment(t *testing.T) {
	t.Helper()
	for _, name := range []string{"CUDA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG"} {
		if value, ok := os.LookupEnv(name); ok {
			t.Cleanup(func() { os.Setenv(name, value) })
			os.Unsetenv(name)
		}
	}
}

func baseAllowlist(f launchFixture, extra ...string) []string {
	return append([]string{"WALDO_PROTOCOL=1", "PATH=" + filepath.Dir(f.python), "LANG=C.UTF-8", "LC_ALL=C.UTF-8", "HOME=" + f.scratch, "PYTHONNOUSERSITE=1", "PYTHONDONTWRITEBYTECODE=1"}, extra...)
}

func TestStartExecutesOnlyTheAllowlistFromTheCheckout(t *testing.T) {
	f := newLaunchFixture(t, standIn)
	for name, value := range map[string]string{"AWS_SECRET_ACCESS_KEY": "sentinel", "PYTHONPATH": "/untrusted", "PYTHONHOME": "/untrusted", "NCCL_IB_HCA": "inherited", "HOME": "/home/operator", "CUDA_VISIBLE_DEVICES": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} {
		t.Setenv(name, value)
	}
	f.request.Args = []string{"--flag"}
	process, err := Start(context.Background(), f.request)
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := io.ReadAll(process.Stdout)
	process.Stdout.Close()
	if err != nil {
		t.Fatal(err)
	}
	if err = process.Wait(); err != nil {
		t.Fatal(err)
	}
	var cwd string
	var args, env []string
	for _, line := range strings.Split(strings.TrimSpace(string(stdout)), "\n") {
		key, value, _ := strings.Cut(line, "=")
		switch key {
		case "cwd":
			cwd = value
		case "arg":
			args = append(args, value)
		case "env":
			env = append(env, value)
		default:
			t.Fatalf("stdout carried a non-frame line %q", line)
		}
	}
	source, err := filepath.EvalSymlinks(f.source)
	if err != nil {
		t.Fatal(err)
	}
	if cwd != source {
		t.Fatalf("cwd = %q, want verified checkout %q", cwd, source)
	}
	if want := []string{"-E", "-s", "-B", "-m", "app", "resolve", "--flag"}; !slices.Equal(args, want) {
		t.Fatalf("argv = %q, want %q", args, want)
	}
	want := baseAllowlist(f, "CUDA_VISIBLE_DEVICES=1", "CUBLAS_WORKSPACE_CONFIG=:4096:8")
	if !slices.Equal(slices.Sorted(slices.Values(env)), slices.Sorted(slices.Values(want))) {
		t.Fatalf("child environment = %q, want exactly %q", env, want)
	}
	if evidence := process.Evidence(); !slices.Equal(evidence.Environment, want) || evidence.Directory != f.source || evidence.Launcher != "python" || evidence.Profile != "single-process" {
		t.Fatalf("evidence = %+v", evidence)
	}
	if got := process.Stderr(); got != "diagnostic\n" {
		t.Fatalf("stderr = %q", got)
	}
}

func TestPrepareArgvAndNCCLPolicyByProfile(t *testing.T) {
	clearHostLaunchEnvironment(t)
	t.Setenv("NCCL_MAX_NCHANNELS", "1")
	f := newLaunchFixture(t, standIn)
	python := f.python
	isolated := []string{python, "-E", "-s", "-B"}
	for _, tc := range []struct {
		name     string
		mutate   func(*Request)
		launcher string
		argv     []string
		nccl     func(base []string) ([]string, error)
	}{
		{name: "single-process", mutate: func(*Request) {}, launcher: "python", argv: append(slices.Clone(isolated), "-m", "app", "resolve")},
		{name: "script", mutate: func(r *Request) { r.Source.Manifest.Entrypoint = application.Entrypoint{Script: "bin/app.py"} }, launcher: "python", argv: append(slices.Clone(isolated), "bin/app.py", "resolve")},
		{name: "distributed-resolve", mutate: func(r *Request) {
			r.Profile, r.World = "distributed", World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}
		}, launcher: "python", argv: append(slices.Clone(isolated), "-m", "app", "resolve")},
		{name: "standalone-train", mutate: func(r *Request) {
			r.Profile, r.Command, r.World = "distributed", "train", World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2}
		}, launcher: "torchrun", argv: slices.Concat(isolated, []string{"-m", "torch.distributed.run", "--max-restarts=0", "--nproc-per-node=2", "--standalone", "--no-python"}, isolated, []string{"-m", "app", "train"}),
			nccl: func(base []string) ([]string, error) {
				return training.NCCLEnvironment(base, 1, net.JoinHostPort("", "0"), "", "", "")
			}},
		{name: "multinode-train", mutate: func(r *Request) {
			r.Profile, r.Command, r.World = "distributed", "train", World{Nodes: 2, NodeRank: 1, ProcessesPerNode: 2, WorldSize: 4, MasterAddress: "10.0.0.1", MasterPort: 29500}
			r.NCCLInterface, r.NCCLHCA = "eth9", "mlx5_4"
		}, launcher: "torchrun", argv: slices.Concat(isolated, []string{"-m", "torch.distributed.run", "--max-restarts=0", "--nproc-per-node=2", "--nnodes=2", "--node-rank=1", "--master-addr=10.0.0.1", "--master-port=29500", "--no-python"}, isolated, []string{"-m", "app", "train"}),
			nccl: func(base []string) ([]string, error) {
				return training.NCCLEnvironment(base, 2, "10.0.0.1:29500", "eth9", "mlx5_4", "")
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := f.request
			r.Source.Manifest.Environments = f.request.Source.Manifest.Environments
			tc.mutate(&r)
			e, err := Prepare(r)
			if err != nil {
				t.Fatal(err)
			}
			if e.Launcher != tc.launcher || !slices.Equal(e.Argv, tc.argv) {
				t.Fatalf("launcher %q argv %q, want %q %q", e.Launcher, e.Argv, tc.launcher, tc.argv)
			}
			want := baseAllowlist(f)
			if tc.nccl != nil {
				if want, err = tc.nccl(want); err != nil {
					t.Fatal(err)
				}
				if !slices.Contains(e.Environment, "NCCL_IB_DISABLE="+map[bool]string{true: "0", false: "1"}[r.NCCLHCA != ""]) {
					t.Fatalf("torchrun launch lacks the shared NCCL policy: %q", e.Environment)
				}
			}
			if !slices.Equal(e.Environment, want) {
				t.Fatalf("environment = %q, want %q", e.Environment, want)
			}
		})
	}
}

func TestPrepareRefusals(t *testing.T) {
	clearHostLaunchEnvironment(t)
	f := newLaunchFixture(t, standIn)
	file := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(file, nil, 0600); err != nil {
		t.Fatal(err)
	}
	distributed := func(w World) func(*Request) {
		return func(r *Request) { r.Profile, r.Command, r.World = "distributed", "train", w }
	}
	for _, tc := range []struct {
		name   string
		mutate func(*Request)
		want   string
	}{
		{"unknown profile", func(r *Request) { r.Profile = "mpi" }, `unsupported launch profile "mpi"`},
		{"undeclared profile", func(r *Request) {
			r.Source.Manifest.LaunchProfiles = []string{"single-process"}
			r.Profile = "distributed"
		}, `trainer does not declare launch profile "distributed"`},
		{"single-process world", func(r *Request) { r.World = World{Nodes: 1, ProcessesPerNode: 2, WorldSize: 2} }, "single-process requires one node and one process"},
		{"no nodes", distributed(World{Nodes: 0, ProcessesPerNode: 1, WorldSize: 1}), "invalid distributed world shape"},
		{"no processes", distributed(World{Nodes: 1, ProcessesPerNode: 0, WorldSize: 1}), "invalid distributed world shape"},
		{"world not nodes times processes", distributed(World{Nodes: 2, ProcessesPerNode: 2, WorldSize: 2}), "invalid distributed world shape"},
		{"ragged world", distributed(World{Nodes: 2, ProcessesPerNode: 2, WorldSize: 5, MasterAddress: "h", MasterPort: 1}), "invalid distributed world shape"},
		{"rank beyond nodes", distributed(World{Nodes: 2, NodeRank: 2, ProcessesPerNode: 1, WorldSize: 2, MasterAddress: "h", MasterPort: 1}), "invalid distributed world shape"},
		{"negative rank", distributed(World{Nodes: 2, NodeRank: -1, ProcessesPerNode: 1, WorldSize: 2, MasterAddress: "h", MasterPort: 1}), "invalid distributed world shape"},
		{"tokenizer distributed", func(r *Request) {
			r.Source.Manifest = tokenizerManifest()
			r.Command = "serve"
			r.Profile, r.World = "distributed", World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
		}, "invalid distributed world shape"},
		{"missing master address", distributed(World{Nodes: 2, ProcessesPerNode: 1, WorldSize: 2, MasterPort: 29500}), "distributed multi-node launch requires master address and port"},
		{"missing master port", distributed(World{Nodes: 2, ProcessesPerNode: 1, WorldSize: 2, MasterAddress: "h"}), "distributed multi-node launch requires master address and port"},
		{"master port overflow", distributed(World{Nodes: 2, ProcessesPerNode: 1, WorldSize: 2, MasterAddress: "h", MasterPort: 65536}), "distributed multi-node launch requires master address and port"},
		{"undeclared command", func(r *Request) { r.Command = "serve" }, `manifest does not declare command "serve"`},
		{"trainer inherits", func(r *Request) { shared := r.Source; r.SharedEnvironment = &shared }, "only tokenizers may inherit trainer environments"},
		{"environment name", func(r *Request) { r.Environment.Identity.Name = "cuda" }, "verified environment does not match selected manifest environment"},
		{"environment kind", func(r *Request) { r.Environment.Identity.Kind = "conda" }, "verified environment does not match selected manifest environment"},
		{"interpreter version", func(r *Request) { r.Environment.Identity.InterpreterVersion = "3.12.4" }, "verified environment does not match selected manifest environment"},
		{"missing lock hash", func(r *Request) { r.Environment.Identity.LockSHA256 = "" }, "verified environment does not match selected manifest environment"},
		{"lock bytes", func(r *Request) { r.Environment.Identity.LockSHA256 = application.Digest([]byte("other lock")) }, "verified environment lock does not match selected manifest environment"},
		{"relative scratch", func(r *Request) { r.Scratch = "scratch" }, `launch paths must be absolute: "scratch"`},
		{"scratch file", func(r *Request) { r.Scratch = file }, "not a directory: " + file},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := f.request
			tc.mutate(&r)
			if _, err := Prepare(r); err == nil || err.Error() != tc.want {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestTokenizerInheritsVerifiedTrainerEnvironment(t *testing.T) {
	clearHostLaunchEnvironment(t)
	f := newLaunchFixture(t, standIn)
	trainer := f.request.Source
	r := f.request
	r.Source = application.ResolvedSource{Directory: t.TempDir(), Manifest: tokenizerManifest()}
	r.Source.Manifest.Environments = nil
	r.Command, r.SharedEnvironment = "serve", &trainer
	e, err := Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	if e.Directory != r.Source.Directory || !slices.Equal(e.Argv, []string{f.python, "-E", "-s", "-B", "-m", "tok", "serve"}) {
		t.Fatalf("tokenizer launch = %+v", e)
	}
	tokenizer := trainer
	tokenizer.Manifest = tokenizerManifest()
	r.SharedEnvironment = &tokenizer
	if _, err := Prepare(r); err == nil || err.Error() != "only tokenizers may inherit trainer environments" {
		t.Fatalf("tokenizer inherited a non-trainer environment: %v", err)
	}
}

func TestEvidenceIsAnIndependentSnapshot(t *testing.T) {
	f := newLaunchFixture(t, standIn)
	process, err := Start(context.Background(), f.request)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, process.Stdout)
	process.Stdout.Close()
	if err = process.Wait(); err != nil {
		t.Fatal(err)
	}
	first := process.Evidence()
	argv, environment := slices.Clone(first.Argv), slices.Clone(first.Environment)
	first.Argv[0], first.Environment[0] = "mutated", "MUTATED=1"
	second := process.Evidence()
	if !slices.Equal(second.Argv, argv) || !slices.Equal(second.Environment, environment) {
		t.Fatalf("evidence aliases process state: %+v", second)
	}
}

func TestWaitReportsExitStatusAndStderr(t *testing.T) {
	f := newLaunchFixture(t, "#!/bin/sh\nprintf 'boom\\n' >&2\nexit 3\n")
	process, err := Start(context.Background(), f.request)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.Copy(io.Discard, process.Stdout)
	process.Stdout.Close()
	err = process.Wait()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 3 || !strings.Contains(err.Error(), "stderr: boom") {
		t.Fatalf("wait error = %v", err)
	}
	if again := process.Wait(); again == nil || again.Error() != err.Error() {
		t.Fatalf("repeated wait = %v", again)
	}
}

func TestLeaderExitTerminatesDescendantsHoldingStdout(t *testing.T) {
	// The descendant holds only the protocol stdout pipe; see the
	// stderr-holding case below for the WaitDelay behavior.
	f := newLaunchFixture(t, "#!/bin/sh\n/bin/sleep 60 2>/dev/null &\nprintf 'pid=%s\\n' \"$!\"\n")
	process, err := Start(context.Background(), f.request)
	if err != nil {
		t.Fatal(err)
	}
	defer process.Stdout.Close()
	done := make(chan []byte, 1)
	go func() {
		data, _ := io.ReadAll(process.Stdout)
		done <- data
	}()
	var output []byte
	select {
	case output = <-done:
	case <-time.After(20 * time.Second):
		t.Fatal("descendant kept protocol stdout open after the leader exited")
	}
	if err := process.Wait(); err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(string(output), "pid=")))
	if err != nil {
		t.Fatalf("stand-in output %q", output)
	}
	// Closing the pipe precedes the end of process exit; allow the kernel to finish.
	for deadline := time.Now().Add(5 * time.Second); alive(pid); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("descendant %d survived its process group", pid)
		}
	}
}

// alive treats zombies as dead: the test container's init may not reap them.
func alive(pid int) bool {
	stat, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	if err != nil {
		return false
	}
	fields := strings.Fields(string(stat[strings.LastIndexByte(string(stat), ')')+1:]))
	return len(fields) > 0 && fields[0] != "Z"
}

func TestCancellationTerminatesProcessGroup(t *testing.T) {
	f := newLaunchFixture(t, "#!/bin/sh\n/bin/sleep 60 &\nwait\n")
	ctx, cancel := context.WithCancel(context.Background())
	process, err := start(ctx, mustPrepare(t, f.request), time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer process.Stdout.Close()
	cancel()
	done := make(chan error, 1)
	go func() { done <- process.Wait() }()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled wait = %v", err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("cancellation did not terminate the process group")
	}
	if _, err := io.ReadAll(process.Stdout); err != nil {
		t.Fatal(err)
	}
}

func mustPrepare(t *testing.T, r Request) Evidence {
	t.Helper()
	e, err := Prepare(r)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestStderrIsCappedWithoutBlockingTheWriter(t *testing.T) {
	var buffer cappedBuffer
	chunk := strings.Repeat("x", StderrLimit/2+1)
	for i := 0; i < 3; i++ {
		if n, err := buffer.Write([]byte(chunk)); err != nil || n != len(chunk) {
			t.Fatalf("write %d = %d, %v; a short write would fail the child's stderr", i, n, err)
		}
	}
	got := buffer.String()
	if want := strings.Repeat("x", StderrLimit) + "\n[stderr truncated]"; got != want {
		t.Fatalf("capped stderr has %d bytes, suffix %q", len(got), got[max(0, len(got)-20):])
	}
	var small cappedBuffer
	_, _ = small.Write([]byte("ok\xff"))
	if got := small.String(); got != "ok�" {
		t.Fatalf("untruncated stderr = %q", got)
	}
}
