// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

// Package application owns declarative external trainer and tokenizer sources.
// It never executes application code.
package application

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"path"
	"regexp"
	"strings"

	"gopkg.in/yaml.v3"
)

type Source struct {
	Repository string `json:"repository" yaml:"repository"`
	Commit     string `json:"commit" yaml:"commit"`
	Path       string `json:"path" yaml:"path"`
}

var commitPattern = regexp.MustCompile(`^[0-9a-f]{40}$`)

func (s Source) Validate() error {
	u, err := url.Parse(s.Repository)
	if err != nil || u.Scheme != "https" || u.Host == "" || u.User != nil || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || strings.ContainsAny(s.Repository, "\\\r\n\t") {
		return fmt.Errorf("application repository must be an HTTPS URL without credentials, query or fragment")
	}
	if !commitPattern.MatchString(s.Commit) {
		return fmt.Errorf("application commit must be a full lowercase git commit hash (SHA-1 only; SHA-256 repositories are not supported)")
	}
	if !relativePath(s.Path) {
		return fmt.Errorf("application path must be rooted in its repository")
	}
	return nil
}
func relativePath(s string) bool {
	return s != "" && !strings.ContainsAny(s, "\\:\x00") && !path.IsAbs(s) && path.Clean(s) == s && s != ".." && !strings.HasPrefix(s, "../")
}

type Entrypoint struct {
	Module string `json:"module,omitempty" yaml:"module,omitempty"`
	Script string `json:"script,omitempty" yaml:"script,omitempty"`
}
type Environment struct {
	Kind   string `json:"kind" yaml:"kind"`
	Lock   string `json:"lock" yaml:"lock"`
	Python string `json:"python" yaml:"python"`
}
type Commands struct {
	Evaluate string `json:"evaluate,omitempty" yaml:"evaluate,omitempty"`
	Resolve  string `json:"resolve,omitempty" yaml:"resolve,omitempty"`
	Train    string `json:"train,omitempty" yaml:"train,omitempty"`
	Serve    string `json:"serve,omitempty" yaml:"serve,omitempty"`
}
type Schemas struct {
	Architecture  string `json:"architecture,omitempty" yaml:"architecture,omitempty"`
	Parameters    string `json:"parameters,omitempty" yaml:"parameters,omitempty"`
	Configuration string `json:"configuration,omitempty" yaml:"configuration,omitempty"`
}
type Manifest struct {
	Tokenizer      *TokenizerFacts        `json:"tokenizer,omitempty" yaml:"tokenizer,omitempty"`
	Kind           string                 `json:"kind" yaml:"kind"`
	Schema         int                    `json:"schema" yaml:"schema"`
	Name           string                 `json:"name" yaml:"name"`
	Protocol       int                    `json:"protocol" yaml:"protocol"`
	Entrypoint     Entrypoint             `json:"entrypoint" yaml:"entrypoint"`
	Commands       Commands               `json:"commands" yaml:"commands"`
	LaunchProfiles []string               `json:"launch_profiles,omitempty" yaml:"launch_profiles,omitempty"`
	Objectives     []string               `json:"objectives,omitempty" yaml:"objectives,omitempty"`
	Output         string                 `json:"output,omitempty" yaml:"output,omitempty"`
	Schemas        Schemas                `json:"schemas" yaml:"schemas"`
	Environments   map[string]Environment `json:"environments" yaml:"environments"`
}

// DecodeStrict accepts exactly one YAML or JSON document and rejects unknown
// fields, including fields nested in application-owned declarations.
func DecodeStrict(data []byte, target any) error {
	if bytes.HasPrefix(bytes.TrimSpace(data), []byte("{")) {
		d := json.NewDecoder(bytes.NewReader(data))
		d.DisallowUnknownFields()
		d.UseNumber()
		if err := d.Decode(target); err != nil {
			return err
		}
		var extra any
		if err := d.Decode(&extra); err != io.EOF {
			return fmt.Errorf("expected exactly one JSON document")
		}
	} else {
		d := yaml.NewDecoder(bytes.NewReader(data))
		d.KnownFields(true)
		if err := d.Decode(target); err != nil {
			return err
		}
		var extra any
		if err := d.Decode(&extra); err != io.EOF {
			return fmt.Errorf("expected exactly one YAML document")
		}
	}
	return nil
}
func Digest(data []byte) string { sum := sha256.Sum256(data); return hex.EncodeToString(sum[:]) }
func ParseManifest(data []byte, kind string) (Manifest, string, error) {
	var m Manifest
	if err := DecodeStrict(data, &m); err != nil {
		return m, "", err
	}
	if err := m.Validate(kind); err != nil {
		return m, "", err
	}
	if m.Kind == "waldo-trainer" && m.Output == "" {
		m.Output = "safetensors"
	}
	return m, Digest(data), nil
}

var modulePattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$`)
var pythonPattern = regexp.MustCompile(`^3\.[0-9]+\.[0-9]+$`)

func (m Manifest) Validate(kind string) error {
	if (kind != "waldo-trainer" && kind != "waldo-tokenizer") || m.Kind != kind || m.Schema != 1 || m.Protocol != 1 {
		return fmt.Errorf("unsupported manifest kind %q schema %d protocol %d (expected %s, schema 1, protocol 1)", m.Kind, m.Schema, m.Protocol, kind)
	}
	if strings.TrimSpace(m.Name) == "" {
		return fmt.Errorf("manifest name is required")
	}
	if (m.Entrypoint.Module == "") == (m.Entrypoint.Script == "") {
		return fmt.Errorf("entrypoint requires exactly one of module or script")
	}
	if m.Entrypoint.Module != "" && !modulePattern.MatchString(m.Entrypoint.Module) {
		return fmt.Errorf("invalid entrypoint module")
	}
	if m.Entrypoint.Script != "" && (!relativePath(m.Entrypoint.Script) || m.Entrypoint.Script == ".") {
		return fmt.Errorf("invalid entrypoint script")
	}
	validCommand := func(s string) bool {
		return s != "" && !strings.HasPrefix(s, "-") && !strings.ContainsAny(s, " \t\r\n\x00")
	}

	if kind == "waldo-trainer" {
		if !validCommand(m.Commands.Resolve) || !validCommand(m.Commands.Train) || !validCommand(m.Commands.Evaluate) || m.Commands.Serve != "" {
			return fmt.Errorf("trainer commands must declare resolve, train and evaluate only")
		}
		if len(m.LaunchProfiles) == 0 || len(m.Objectives) == 0 {
			return fmt.Errorf("trainer launch_profiles and objectives are required")
		}
		for _, v := range m.LaunchProfiles {
			if v != "single-process" && v != "distributed" {
				return fmt.Errorf("unsupported launch profile %q", v)
			}
		}
		for _, v := range m.Objectives {
			if v != "causal-language-modeling" && v != "assistant-response-modeling" {
				return fmt.Errorf("unsupported objective %q", v)
			}
		}
	} else if !validCommand(m.Commands.Serve) || m.Commands.Resolve != "" || m.Commands.Train != "" || m.Commands.Evaluate != "" || len(m.LaunchProfiles) > 0 || len(m.Objectives) > 0 || m.Output != "" {
		return fmt.Errorf("tokenizer manifest must declare serve only, without trainer capabilities")
	}
	if kind == "waldo-trainer" {
		if m.Output != "" && m.Output != "safetensors" && m.Output != "huggingface" {
			return fmt.Errorf("unsupported output profile")
		}
		if !relativePath(m.Schemas.Architecture) || m.Schemas.Architecture == "." || !relativePath(m.Schemas.Parameters) || m.Schemas.Parameters == "." || m.Schemas.Configuration != "" {
			return fmt.Errorf("trainer requires architecture and parameters schema paths")
		}
	} else if !relativePath(m.Schemas.Configuration) || m.Schemas.Configuration == "." || m.Schemas.Architecture != "" || m.Schemas.Parameters != "" {
		return fmt.Errorf("tokenizer requires configuration schema path")
	}
	if kind == "waldo-trainer" && m.Tokenizer != nil {
		return fmt.Errorf("trainer cannot declare tokenizer facts")
	}
	if kind == "waldo-tokenizer" && m.Tokenizer == nil {
		return fmt.Errorf("tokenizer manifest requires static tokenizer facts")
	}
	if m.Tokenizer != nil {
		if err := m.Tokenizer.Validate(); err != nil {
			return err
		}
	}
	if kind == "waldo-trainer" && len(m.Environments) == 0 {
		return fmt.Errorf("named environments are required")
	}
	for name, e := range m.Environments {
		if name == "" || e.Kind != "python-lock" || !relativePath(e.Lock) || e.Lock == "." || !pythonPattern.MatchString(e.Python) {
			return fmt.Errorf("environment %q requires kind python-lock, a relative lock path and an exact Python 3.x.y version", name)
		}
	}
	return nil
}

type TokenizerFacts struct {
	Name           string         `json:"name" yaml:"name"`
	VocabularySize int            `json:"vocabulary_size" yaml:"vocabulary_size"`
	SpecialTokens  map[string]int `json:"special_tokens" yaml:"special_tokens"`
	Deterministic  bool           `json:"deterministic" yaml:"deterministic"`
}

func (f TokenizerFacts) Validate() error {
	if f.Name == "" || f.VocabularySize < 3 || !f.Deterministic {
		return fmt.Errorf("tokenizer requires a name, vocabulary and deterministic encoding")
	}
	for _, key := range []string{"pad", "bos", "eos"} {
		id, ok := f.SpecialTokens[key]
		if !ok || id < 0 || id >= f.VocabularySize {
			return fmt.Errorf("tokenizer requires valid %s token", key)
		}
	}
	for _, id := range f.SpecialTokens {
		if id < 0 || id >= f.VocabularySize {
			return fmt.Errorf("tokenizer special token outside vocabulary")
		}
	}
	return nil
}
