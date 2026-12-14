// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package application

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// ParameterSchema validates a pinned, self-contained JSON Schema without executing code.
type ParameterSchema struct {
	raw    []byte
	schema *jsonschema.Schema
}

func (s *ParameterSchema) Document() []byte { return bytes.Clone(s.raw) }
func (s *ParameterSchema) SHA256() string   { return Digest(s.raw) }

type noSchemaDownloads struct{}

func (noSchemaDownloads) Load(url string) (any, error) {
	return nil, fmt.Errorf("schema reference %s is not in the pinned document", url)
}
func CompileSchema(raw []byte, architecture bool) (*ParameterSchema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	if obj, ok := doc.(map[string]any); ok {
		if dialect, ok := obj["$schema"]; ok && dialect != "https://json-schema.org/draft/2020-12/schema" {
			return nil, fmt.Errorf("schema must use JSON Schema 2020-12")
		}
	}
	c := jsonschema.NewCompiler()
	c.DefaultDraft(jsonschema.Draft2020)
	c.UseLoader(noSchemaDownloads{})
	const location = "https://waldo.invalid/static-schema"
	if err = c.AddResource(location, doc); err != nil {
		return nil, err
	}
	compiled, err := c.Compile(location)
	if err != nil {
		return nil, err
	}
	return &ParameterSchema{bytes.Clone(raw), compiled}, nil
}
func (s *ParameterSchema) Validate(value any) error {
	raw, err := json.Marshal(value)
	if err != nil {
		return err
	}
	v, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return err
	}
	return s.schema.Validate(v)
}

// Split retains all trainer parameters in portable identity. Launch facts are
// declared separately; annotations cannot remove trainer settings from identity.
func (s *ParameterSchema) Split(value map[string]any) (map[string]any, map[string]any, error) {
	if err := s.Validate(value); err != nil {
		return nil, nil, err
	}
	return value, map[string]any{}, nil
}
func (source ResolvedSource) LoadSchema(name string, architecture bool) (*ParameterSchema, error) {
	if !relativePath(name) || name == "." {
		return nil, fmt.Errorf("invalid schema path")
	}
	if err := rejectLinks(source.Directory); err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(filepath.Join(source.Directory, filepath.FromSlash(name)))
	if err != nil {
		return nil, err
	}
	schema, err := CompileSchema(raw, architecture)
	if err != nil {
		return nil, fmt.Errorf("schema %s: %w", name, err)
	}
	return schema, nil
}
