// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

// Package pythonenv creates and verifies external application environments.
// It never imports or executes installed application packages.
package pythonenv

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"time"

	"github.com/openwaldo/waldo/internal/training"
)

// Identity is portable environment evidence for the external BOM builder.
// Cache and installer observations deliberately live in RunEvidence instead.
type Identity struct {
	Name               string `json:"name"`
	Kind               string `json:"kind"`
	LockSHA256         string `json:"lock_sha256"`
	InterpreterVersion string `json:"interpreter_version"`
}

// RunEvidence adds a private cache location to the native run evidence type.
// Only ExternalEnvironmentEvidence is suitable for a published run BOM.
type RunEvidence struct {
	training.ExternalEnvironmentEvidence
	CachePath string `json:"cache_path"`
}

type Result struct {
	Identity Identity    `json:"identity"`
	Run      RunEvidence `json:"run"`
}

// Request uses an explicitly selected trusted base Python (3.11+ with pip
// 22.3+). Lock is the resolved manifest lock path; PythonVersion is its exact
// interpreter pin. The helper and installer never run inside the application
// checkout. The caller must resolve/verify that checkout before this call.
type Request struct {
	Name          string `json:"name"`
	Lock          string `json:"lock"`
	PythonVersion string `json:"python_version"`
	Cache         string `json:"cache"`
	Python        string `json:"-"`
}

//go:embed environment.py
var helper string

// Ensure creates on a miss and independently verifies on every use. Entries
// are published atomically and never repaired or modified on cache hits.
func Ensure(ctx context.Context, request Request) (Result, error) {
	return invoke(ctx, request, "ensure")
}

// Verify checks an existing managed cache entry without installing anything.
func Verify(ctx context.Context, request Request) (Result, error) {
	return invoke(ctx, request, "verify")
}

func invoke(ctx context.Context, request Request, action string) (Result, error) {
	var result Result
	if request.Name == "" || request.Python == "" || request.PythonVersion == "" || request.Cache == "" || request.Lock == "" {
		return result, fmt.Errorf("python-lock requires name, interpreter, exact version, lock and cache")
	}
	var err error
	request.Lock, err = filepath.Abs(request.Lock)
	if err != nil {
		return result, err
	}
	request.Cache, err = filepath.Abs(request.Cache)
	if err != nil {
		return result, err
	}
	python, err := exec.LookPath(request.Python)
	if err != nil {
		return result, err
	}
	python, err = filepath.Abs(python)
	if err != nil {
		return result, err
	}
	dir, err := os.MkdirTemp("", "waldo-python-env-")
	if err != nil {
		return result, err
	}
	defer os.RemoveAll(dir)
	script := filepath.Join(dir, "environment.py")
	if err := os.WriteFile(script, []byte(helper), 0600); err != nil {
		return result, err
	}
	data, err := json.Marshal(request)
	if err != nil {
		return result, err
	}
	command := exec.CommandContext(ctx, python, "-I", "-B", script, action)
	command.Cancel = func() error { return command.Process.Signal(os.Interrupt) }
	command.WaitDelay = 5 * time.Second
	command.Dir = dir
	// No Python, pip, proxy or user configuration leaks into installation.
	command.Env = []string{"PATH=/usr/bin:/bin", "HOME=" + dir, "LANG=C.UTF-8"}
	command.Stdin = bytes.NewReader(data)
	var stderr bytes.Buffer
	command.Stderr = &stderr
	output, err := command.Output()
	if err != nil {
		return result, fmt.Errorf("python-lock %s: %w: %s", action, err, stderr.String())
	}
	if err := json.Unmarshal(output, &result); err != nil {
		return result, fmt.Errorf("decode environment evidence: %w", err)
	}
	return result, nil
}

func (e Identity) Validate() error {
	if !regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,63}$`).MatchString(e.Name) || e.Kind != "python-lock" || !regexp.MustCompile(`^[0-9a-f]{64}$`).MatchString(e.LockSHA256) || !regexp.MustCompile(`^3\.[0-9]+\.[0-9]+$`).MatchString(e.InterpreterVersion) {
		return fmt.Errorf("invalid portable application environment")
	}
	return nil
}
