// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package pythonenv

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/testpython"
)

func TestEnvironmentHelperRoundTrip(t *testing.T) {
	interpreter := testpython.Require(t)
	python := interpreter.Path

	dir := t.TempDir()
	t.Cleanup(func() {
		_ = filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
			if err == nil && info.IsDir() {
				return os.Chmod(path, 0755)
			}
			return err
		})
	})
	lock := filepath.Join(dir, "pylock.toml")
	if err := os.WriteFile(lock, []byte("lock-version = \"1.0\"\ncreated-by = \"waldo-test\"\npackages = []\n"), 0600); err != nil {
		t.Fatal(err)
	}
	request := Request{Name: "cpu", Python: python, PythonVersion: interpreter.Version, Lock: lock, Cache: filepath.Join(dir, "cache")}
	result, err := Ensure(context.Background(), request)
	if err != nil {
		t.Fatal(err)
	}
	if result.Identity.Name != "cpu" || result.Identity.Kind != "python-lock" || len(result.Identity.LockSHA256) != 64 || len(result.Run.InterpreterSHA256) != 64 || result.Run.Installer != "pip" {
		t.Fatalf("unexpected result: %+v", result)
	}
	verified, err := Verify(context.Background(), request)
	if err != nil {
		t.Fatal(err)
	}
	if result.Identity != verified.Identity || result.Run.CachePath != verified.Run.CachePath {
		t.Fatal("verification changed identity or cache")
	}
	if err := os.Chmod(filepath.Join(result.Run.CachePath, "bin"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(result.Run.CachePath, "bin", "extra"), []byte("extra"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Ensure(context.Background(), request); err == nil || !strings.Contains(err.Error(), "unattested extra file") {
		t.Fatalf("cache corruption accepted: %v", err)
	}
}

func TestEnvironmentRequiresExplicitInputs(t *testing.T) {
	if _, err := Ensure(context.Background(), Request{}); err == nil {
		t.Fatal("empty request accepted")
	}
}

// The trusted helper runs with -I -B and a fixed environment; no caller
// Python, pip, proxy or credential variable reaches installation.
func TestEnvironmentHelperIsolation(t *testing.T) {
	dir := t.TempDir()
	record := filepath.Join(dir, "record")
	python := filepath.Join(dir, "python")
	script := "#!/bin/sh\n{ printf 'ARGS %s\\n' \"$*\"; env; } > " + record + "\ncat >/dev/null\n" +
		`printf '%s\n' '{"identity":{"name":"cpu","kind":"python-lock","lock_sha256":"` + strings.Repeat("a", 64) + `","interpreter_version":"3.12.3"},"run":{"cache_path":"/cache"}}'` + "\n"
	if err := os.WriteFile(python, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"PIP_INDEX_URL", "PYTHONPATH", "HTTPS_PROXY", "WALDO_SECRET"} {
		t.Setenv(name, "leaked")
	}
	result, err := Verify(context.Background(), Request{Name: "cpu", Python: python, PythonVersion: "3.12.3", Lock: filepath.Join(dir, "pylock.toml"), Cache: filepath.Join(dir, "cache")})
	if err != nil || result.Identity.Name != "cpu" {
		t.Fatalf("%+v %v", result, err)
	}
	raw, err := os.ReadFile(record)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, line := range strings.Split(strings.TrimSpace(string(raw)), "\n") {
		if strings.HasPrefix(line, "ARGS ") {
			if !strings.HasPrefix(line, "ARGS -I -B ") || !strings.HasSuffix(line, " verify") {
				t.Fatalf("helper not isolated: %s", line)
			}
			continue
		}
		name, _, _ := strings.Cut(line, "=")
		names = append(names, name)
	}
	allowed := map[string]bool{"PATH": true, "HOME": true, "LANG": true, "PWD": true, "SHLVL": true, "_": true, "OLDPWD": true}
	for _, name := range names {
		if !allowed[name] {
			t.Fatalf("helper environment leaked %s: %s", name, raw)
		}
	}
}

func TestPortableIdentityValidation(t *testing.T) {
	good := Identity{Name: "cpu", Kind: "python-lock", LockSHA256: strings.Repeat("a", 64), InterpreterVersion: "3.12.3"}
	if err := good.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, mutate := range map[string]func(*Identity){
		"kind":       func(i *Identity) { i.Kind = "venv" },
		"name":       func(i *Identity) { i.Name = "CPU/../x" },
		"lock":       func(i *Identity) { i.LockSHA256 = "abc" },
		"inexact":    func(i *Identity) { i.InterpreterVersion = "3.12" },
		"python two": func(i *Identity) { i.InterpreterVersion = "2.7.18" },
		"suffix":     func(i *Identity) { i.InterpreterVersion = "3.12.3+local" },
	} {
		t.Run(name, func(t *testing.T) {
			changed := good
			mutate(&changed)
			if err := changed.Validate(); err == nil {
				t.Fatal("accepted")
			}
		})
	}
}
