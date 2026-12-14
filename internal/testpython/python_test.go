// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package testpython

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name, response string
		good           bool
	}{
		{"found", "echo 3.12.9", true},
		{"too old", "echo 'Python >= 3.11 required; found 3.9.21'; exit 1", false},
		{"missing pip", "echo 'No module named pip'; exit 1", false},
		{"missing venv", "echo 'No module named venv'; exit 1", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			candidate := filepath.Join(dir, "python3")
			if err := os.WriteFile(candidate, []byte("#!/bin/sh\n"+tc.response+"\n"), 0700); err != nil {
				t.Fatal(err)
			}
			t.Setenv("PATH", dir)
			found, err := Find("")
			if (err == nil) != tc.good {
				t.Fatalf("found=%+v error=%v", found, err)
			}
			if tc.good && (found.Path != candidate || found.Version != "3.12.9") {
				t.Fatalf("wrong interpreter: %+v", found)
			}
			// Override must be exclusive even with a valid default on PATH.
			if err := os.WriteFile(candidate, []byte("#!/bin/sh\necho 3.12.9\n"), 0700); err != nil {
				t.Fatal(err)
			}
			_, err = Find(filepath.Join(dir, "missing"))
			if err == nil || !strings.Contains(err.Error(), "unavailable") {
				t.Fatalf("ignored override: %v", err)
			}
			chosen, err := Find(candidate)
			if err != nil || chosen.Path != candidate {
				t.Fatalf("override: %+v %v", chosen, err)
			}
		})
	}
}
func TestRealInterpreter(t *testing.T) {
	interpreter := Require(t)
	if interpreter.Version == "" {
		t.Fatal("actual version not recorded")
	}
}

// Exercise the real probe, independently of executable discovery stubs.
func TestProbeRequirements(t *testing.T) {
	python := Require(t)
	for _, module := range []string{"pip", "venv", "ensurepip"} {
		t.Run(module, func(t *testing.T) {
			script := "import builtins\noriginal = builtins.__import__\ndef checked(name, *args, **kwargs):\n    if name == " + strconv.Quote(module) + ": raise ImportError('missing ' + name)\n    return original(name, *args, **kwargs)\nbuiltins.__import__ = checked\n" + probe
			output, err := exec.Command(python.Path, "-I", "-B", "-c", script).CombinedOutput()
			if err == nil || !strings.Contains(string(output), "missing "+module) {
				t.Fatalf("missing module accepted: %s %v", output, err)
			}
		})
	}
	output, err := exec.Command(python.Path, "-I", "-B", "-c", "import sys; sys.version_info = (3, 9, 0)\n"+probe).CombinedOutput()
	if err == nil || !strings.Contains(string(output), "Python >= 3.11 required") {
		t.Fatalf("old version accepted: %s %v", output, err)
	}
}
