// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

// The shell entry points run this command; exercise it as a process.
func TestMain(m *testing.M) {
	if os.Getenv("WALDO_TESTPYTHON_RUN_MAIN") == "1" {
		main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func runMain(t *testing.T, env ...string) (string, string, error) {
	t.Helper()
	command := exec.Command(os.Args[0])
	command.Env = append([]string{"WALDO_TESTPYTHON_RUN_MAIN=1", "PATH=" + t.TempDir()}, env...)
	var stdout, stderr bytes.Buffer
	command.Stdout, command.Stderr = &stdout, &stderr
	err := command.Run()
	return stdout.String(), stderr.String(), err
}

func TestShellHelperOverridesAndSkips(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, []byte("#!/bin/sh\n"+body+"\n"), 0700); err != nil {
			t.Fatal(err)
		}
		return path
	}
	application := write("application", "echo 3.12.1")
	legacy := write("legacy", "echo 3.13.2")
	old := write("old", "echo 'Python >= 3.11 required; found 3.10.4'; exit 1")

	stdout, stderr, err := runMain(t, "WALDO_APPLICATION_PYTHON="+application, "WALDO_PYTHON="+legacy)
	if err != nil || stdout != application+"\n" || !strings.Contains(stderr, "Python 3.12.1") {
		t.Fatalf("application override: %q %q %v", stdout, stderr, err)
	}
	stdout, stderr, err = runMain(t, "WALDO_PYTHON="+legacy)
	if err != nil || stdout != legacy+"\n" || !strings.Contains(stderr, "Python 3.13.2") {
		t.Fatalf("WALDO_PYTHON fallback: %q %q %v", stdout, stderr, err)
	}
	// Callers use `python=$(...) || exit 0`; failure must be non-zero with no path.
	stdout, stderr, err = runMain(t, "WALDO_APPLICATION_PYTHON="+old, "WALDO_PYTHON="+legacy)
	if err == nil || stdout != "" || !strings.Contains(stderr, "Python skipped") || !strings.Contains(stderr, "found 3.10.4") {
		t.Fatalf("unsuitable override: %q %q %v", stdout, stderr, err)
	}
	stdout, _, err = runMain(t)
	if err == nil || stdout != "" {
		t.Fatalf("missing interpreter: %q %v", stdout, err)
	}
}

// shellHelper runs a function from testing/interpreter.sh with a PATH holding
// only the given fake interpreters: no Go, no other tools.
func shellHelper(t *testing.T, fakes map[string]string, function string, env ...string) (string, string, int) {
	t.Helper()
	bin := t.TempDir()
	for name, body := range fakes {
		if err := os.WriteFile(filepath.Join(bin, name), []byte("#!/bin/sh\n"+body+"\n"), 0700); err != nil {
			t.Fatal(err)
		}
	}
	script, err := filepath.Abs("../../../testing/interpreter.sh")
	if err != nil {
		t.Fatal(err)
	}
	command := exec.Command("/bin/sh", "-c", ". \"$1\"; eval \"$2\"", "sh", script, function)
	command.Env = append([]string{"PATH=" + bin}, env...)
	var stdout, stderr bytes.Buffer
	command.Stdout, command.Stderr = &stdout, &stderr
	code := 0
	if err := command.Run(); err != nil {
		exit, ok := err.(*exec.ExitError)
		if !ok {
			t.Fatal(err)
		}
		code = exit.ExitCode()
	}
	return strings.ReplaceAll(stdout.String(), bin, "BIN"), stderr.String(), code
}

// Native scripts select as on upstream/main: WALDO_PYTHON, python3, python.
func TestShellNativeChainOrderWithoutGo(t *testing.T) {
	ok := "exit 0"
	got, _, code := shellHelper(t, map[string]string{"python3": ok, "python": ok}, "waldo_test_python")
	if code != 0 || got != "BIN/python3\n" {
		t.Fatalf("python3 before python: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python": ok}, "waldo_test_python")
	if code != 0 || got != "BIN/python\n" {
		t.Fatalf("python fallback: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python3": ok, "python": ok, "custom": ok}, "waldo_test_python", "WALDO_PYTHON=custom")
	if code != 0 || got != "BIN/custom\n" {
		t.Fatalf("WALDO_PYTHON first: %q %d", got, code)
	}
	// An unusable WALDO_PYTHON does not hide the rest of the chain.
	got, _, code = shellHelper(t, map[string]string{"python3": ok}, "waldo_test_python", "WALDO_PYTHON=missing")
	if code != 0 || got != "BIN/python3\n" {
		t.Fatalf("chain after bad WALDO_PYTHON: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python": ok, "python3": ok}, "waldo_test_python_candidates")
	if code != 0 || got != "BIN/python3\nBIN/python\n" {
		t.Fatalf("candidate list: %q %d", got, code)
	}
	got, stderr, code := shellHelper(t, nil, "waldo_test_python")
	if code == 0 || got != "" || !strings.Contains(stderr, "Python skipped") {
		t.Fatalf("no interpreter: %q %q %d", got, stderr, code)
	}
}

// python3 without ensurepip still serves native scripts, but not environment builds.
func TestShellNativeNeedsNoEnsurepip(t *testing.T) {
	noEnsurepip := `case "$*" in *ensurepip*) echo "No module named ensurepip" >&2; exit 1;; esac; exit 0`
	fakes := map[string]string{"python3": noEnsurepip}
	got, _, code := shellHelper(t, fakes, "waldo_test_python")
	if code != 0 || got != "BIN/python3\n" {
		t.Fatalf("native: %q %d", got, code)
	}
	got, _, code = shellHelper(t, fakes, "waldo_test_python_with 'import torch'")
	if code != 0 || got != "BIN/python3\n" {
		t.Fatalf("native capability probe: %q %d", got, code)
	}
	got, stderr, code := shellHelper(t, fakes, "waldo_test_python_env")
	if code == 0 || got != "" || !strings.Contains(stderr, "Python skipped") {
		t.Fatalf("environment entry point: %q %q %d", got, stderr, code)
	}
}

func TestShellEnvironmentHelperWithoutGo(t *testing.T) {
	good := `case "$*" in *ensurepip*) echo 3.12.1; exit 0;; esac; exit 0`
	old := `echo "Python >= 3.11 required; found 3.10.4"; exit 1`
	got, stderr, code := shellHelper(t, map[string]string{"python3": old, "python3.12": good}, "waldo_test_python_env")
	if code != 0 || got != "BIN/python3.12\n" || !strings.Contains(stderr, "Python 3.12.1") {
		t.Fatalf("versioned fallback: %q %q %d", got, stderr, code)
	}
	got, stderr, code = shellHelper(t, map[string]string{"old": old, "python3": good}, "waldo_test_python_env", "WALDO_APPLICATION_PYTHON=old")
	if code == 0 || got != "" || !strings.Contains(stderr, "found 3.10.4") {
		t.Fatalf("override must not fall back: %q %q %d", got, stderr, code)
	}
}

// The hostfile acceptance script runs only when a hostfile is passed, so a host
// with no interpreter at all (here: only the tools the script itself needs) is a
// failure with a reason, never a skip.
func TestHostfileScriptFailsWithoutInterpreter(t *testing.T) {
	bin := t.TempDir()
	for _, tool := range []string{"awk", "dirname", "uname"} {
		path, err := exec.LookPath(tool)
		if err != nil {
			t.Skip(tool + " unavailable")
		}
		if err := os.Symlink(path, filepath.Join(bin, tool)); err != nil {
			t.Fatal(err)
		}
	}
	if runtime.GOOS != "linux" {
		t.Skip("hostfile acceptance requires Linux")
	}
	hostfile := filepath.Join(t.TempDir(), "hosts")
	if err := os.WriteFile(hostfile, []byte("a\nb\n"), 0600); err != nil {
		t.Fatal(err)
	}
	script, err := filepath.Abs("../../../testing/e2e/model-torchtitan-hostfile.sh")
	if err != nil {
		t.Fatal(err)
	}
	command := exec.Command("/bin/sh", script, hostfile, "indexes/small")
	command.Env = []string{"PATH=" + bin}
	output, err := command.CombinedOutput()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 1 || strings.Contains(string(output), "skipped") ||
		!strings.Contains(string(output), "requires a usable GPU TorchTitan runtime") {
		t.Fatalf("expected exit 1 with a reason: %q %v", output, err)
	}
}

// Candidate selection details the native chain relies on: the application
// override comes first, extra candidates come last, a path is listed once,
// and a capability probe skips interpreters that fail it.
func TestShellNativeCandidateDetails(t *testing.T) {
	ok := "exit 0"
	got, _, code := shellHelper(t, map[string]string{"app": ok, "custom": ok, "python3": ok}, "waldo_test_python", "WALDO_APPLICATION_PYTHON=app", "WALDO_PYTHON=custom")
	if code != 0 || got != "BIN/app\n" {
		t.Fatalf("WALDO_APPLICATION_PYTHON before WALDO_PYTHON: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python": ok, "python3": ok, "extra": ok}, "waldo_test_python_candidates extra")
	if code != 0 || got != "BIN/python3\nBIN/python\nBIN/extra\n" {
		t.Fatalf("extra candidates after the chain: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python": ok, "python3": ok}, "waldo_test_python_candidates python3", "WALDO_PYTHON=python3")
	if code != 0 || got != "BIN/python3\nBIN/python\n" {
		t.Fatalf("a candidate is listed once: %q %d", got, code)
	}
	noTorch := `case "$*" in *torch*) exit 1;; esac; exit 0`
	got, _, code = shellHelper(t, map[string]string{"python3": noTorch, "python": ok}, "waldo_test_python_with 'import torch'")
	if code != 0 || got != "BIN/python\n" {
		t.Fatalf("capability probe skips python3 without torch: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"python3": noTorch}, "waldo_test_python_with 'import torch'")
	if code == 0 || got != "" {
		t.Fatalf("no candidate passes the probe: %q %d", got, code)
	}
}

// Environment entry points: an explicit helper wins, WALDO_APPLICATION_PYTHON
// takes precedence over WALDO_PYTHON, and an unsuitable WALDO_PYTHON never
// falls back to python3.
func TestShellEnvironmentOverrides(t *testing.T) {
	good := `case "$*" in *ensurepip*) echo 3.12.1; exit 0;; esac; exit 0`
	old := `echo "Python >= 3.11 required; found 3.10.4"; exit 1`
	got, _, code := shellHelper(t, map[string]string{"helper": "echo /opt/helper-python", "python3": good}, "waldo_test_python_env", "WALDO_TEST_PYTHON_HELPER=helper")
	if code != 0 || got != "/opt/helper-python\n" {
		t.Fatalf("WALDO_TEST_PYTHON_HELPER: %q %d", got, code)
	}
	got, _, code = shellHelper(t, map[string]string{"app": good, "legacy": old}, "waldo_test_python_env", "WALDO_APPLICATION_PYTHON=app", "WALDO_PYTHON=legacy")
	if code != 0 || got != "BIN/app\n" {
		t.Fatalf("WALDO_APPLICATION_PYTHON over WALDO_PYTHON: %q %d", got, code)
	}
	got, stderr, code := shellHelper(t, map[string]string{"legacy": old, "python3": good}, "waldo_test_python_env", "WALDO_PYTHON=legacy")
	if code == 0 || got != "" || !strings.Contains(stderr, "found 3.10.4") {
		t.Fatalf("unsuitable WALDO_PYTHON must not fall back: %q %q %d", got, stderr, code)
	}
}

// The environment probe itself, run by a real interpreter: it requires
// Python >= 3.11 and runs isolated (-I), so a planted module on PYTHONPATH
// cannot satisfy or break the pip, venv and ensurepip check.
func TestShellEnvironmentProbeWithRealInterpreter(t *testing.T) {
	real := ""
	for _, name := range []string{"python3", "python"} {
		if path, err := exec.LookPath(name); err == nil {
			if exec.Command(path, "-I", "-c", "import sys, pip, venv, ensurepip; sys.exit(sys.version_info < (3, 11))").Run() == nil {
				real = path
				break
			}
		}
	}
	if real == "" {
		t.Skip("no Python >= 3.11 with pip, venv and ensurepip on PATH")
	}
	// Report 3.10 to the probe while running the real interpreter.
	older := fmt.Sprintf(`last=; for a in "$@"; do last=$a; done; exec %q -I -B -c "import sys; sys.version_info = (3, 10, 4); $last"`, real)
	got, stderr, code := shellHelper(t, map[string]string{"python3": older}, "waldo_test_python_env")
	if code == 0 || got != "" || !strings.Contains(stderr, "Python >= 3.11 required") {
		t.Fatalf("probe accepted Python 3.10: %q %q %d", got, stderr, code)
	}
	planted := t.TempDir()
	if err := os.WriteFile(filepath.Join(planted, "venv.py"), []byte("raise ImportError('planted venv')\n"), 0600); err != nil {
		t.Fatal(err)
	}
	passthrough := fmt.Sprintf(`exec %q "$@"`, real)
	got, stderr, code = shellHelper(t, map[string]string{"python3": passthrough}, "waldo_test_python_env", "PYTHONPATH="+planted)
	if code != 0 || got != "BIN/python3\n" {
		t.Fatalf("probe was not isolated from PYTHONPATH: %q %q %d", got, stderr, code)
	}
}
