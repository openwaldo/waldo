// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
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
