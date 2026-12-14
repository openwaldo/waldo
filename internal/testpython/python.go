// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

// Package testpython owns interpreter discovery for Go and shell test fixtures.
package testpython

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

type Interpreter struct {
	Path    string
	Version string
}

const probe = `import sys
if sys.version_info < (3, 11):
    raise SystemExit("Python >= 3.11 required; found " + sys.version.split()[0])
import pip, venv, ensurepip
print('.'.join(map(str, sys.version_info[:3])))
`

// Find honors an explicit override without falling back if it is unsuitable.
func Find(override string) (Interpreter, error) {
	candidates := []string{"python3", "python3.14", "python3.13", "python3.12", "python3.11", "python"}
	if override != "" {
		candidates = []string{override}
	}
	var reasons []string
	for _, candidate := range candidates {
		path, err := exec.LookPath(candidate)
		if err != nil {
			reasons = append(reasons, candidate+": unavailable")
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		output, err := exec.CommandContext(ctx, path, "-I", "-B", "-c", probe).CombinedOutput()
		cancel()
		version := strings.TrimSpace(string(output))
		if err == nil {
			return Interpreter{path, version}, nil
		}
		reasons = append(reasons, candidate+": "+version)
	}
	return Interpreter{}, fmt.Errorf("Python >= 3.11 with pip and venv unavailable (%s)", strings.Join(reasons, "; "))
}

func Require(t testing.TB) Interpreter {
	t.Helper()
	interpreter, err := Find(os.Getenv("WALDO_APPLICATION_PYTHON"))
	if err != nil {
		t.Skip(err)
	}
	t.Logf("Python fixture: %s (%s)", interpreter.Path, interpreter.Version)
	return interpreter
}
