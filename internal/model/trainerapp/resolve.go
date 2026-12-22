// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

// Package trainerapp implements external trainer protocol 1. It does not create
// model/run state; its caller persists identity and verifies produced artifacts.
package trainerapp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"strings"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/training"
)

const Protocol = 1
const FrameLimit = 16 << 20

type Schemas struct {
	Architecture json.RawMessage `json:"architecture"`
	Parameters   json.RawMessage `json:"parameters"`
}
type Device = training.ExternalDevice
type Runtime struct {
	Frameworks map[string]string `json:"frameworks"`
	Devices    []Device          `json:"devices"`
	Driver     string            `json:"driver"`
	CUDA       string            `json:"cuda"`
}
type Client struct {
	request                  applaunch.Request
	architecture, parameters *application.ParameterSchema
	evidence                 []applaunch.Evidence
}

// Open validates manifest capabilities and static schemas without launching code.
func Open(ctx context.Context, request applaunch.Request, objectives []string) (*Client, error) {
	m := request.Source.Manifest
	if err := m.Validate("waldo-trainer"); err != nil {
		return nil, err
	}
	if request.Profile == "" {
		request.Profile = "single-process"
	}
	if request.World == (applaunch.World{}) {
		request.World = applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
	}
	for _, o := range objectives {
		if !slices.Contains(m.Objectives, o) {
			return nil, fmt.Errorf("unsupported objective %s", o)
		}
	}
	if !slices.Contains(m.LaunchProfiles, request.Profile) {
		return nil, fmt.Errorf("unsupported launch profile %s", request.Profile)
	}
	a, err := request.Source.LoadSchema(m.Schemas.Architecture, true)
	if err != nil {
		return nil, err
	}
	p, err := request.Source.LoadSchema(m.Schemas.Parameters, false)
	if err != nil {
		return nil, err
	}
	return &Client{request: request, architecture: a, parameters: p}, nil
}
func (c *Client) Schemas() Schemas {
	return Schemas{c.architecture.Document(), c.parameters.Document()}
}
func (c *Client) Evidence() []applaunch.Evidence {
	b, _ := json.Marshal(c.evidence)
	var e []applaunch.Evidence
	_ = json.Unmarshal(b, &e)
	return e
}

type World struct {
	applaunch.World
	Devices []Device `json:"devices"`
}
type Parameters struct {
	ExternalTrainerParameters map[string]any `json:"external_trainer_parameters"`
}
type ResolveRequest struct {
	Kind         string                          `json:"kind"`
	Protocol     int                             `json:"protocol"`
	Architecture map[string]any                  `json:"architecture"`
	Parameters   Parameters                      `json:"parameters"`
	Data         training.ExternalDataParameters `json:"data"`
	World        World                           `json:"world"`
}
type Batch struct {
	MicroBatchSequences int64 `json:"micro_batch_sequences"`
	AccumulationSteps   int64 `json:"accumulation_steps"`
	WorldSize           int64 `json:"world_size"`
}
type resolvedFrame struct {
	Runtime    Runtime    `json:"runtime"`
	Kind       string     `json:"kind"`
	Protocol   int        `json:"protocol"`
	Parameters Parameters `json:"parameters"`
	Batch      Batch      `json:"batch"`
}
type Resolved struct {
	Runtime          Runtime        `json:"runtime"`
	Parameters       map[string]any `json:"parameters"`
	ParametersSHA256 string         `json:"parameters_sha256"`
	Batch            Batch          `json:"batch"`
}

// Resolve always performs both calls, including on a single-process host.
// The complete trainer-parameter hash enters portable identity.
func (c *Client) Resolve(ctx context.Context, architecture, parameters map[string]any, data training.ExternalDataParameters, world World) (Resolved, error) {
	var zero Resolved
	a, err := normalize(architecture)
	if err != nil {
		return zero, err
	}
	p, err := normalize(parameters)
	if err != nil {
		return zero, err
	}
	if err = c.architecture.Validate(a); err != nil {
		return zero, fmt.Errorf("architecture: %w", err)
	}
	if err = c.parameters.Validate(p); err != nil {
		return zero, fmt.Errorf("compose parameters: %w", err)
	}
	if world.WorldSize < 1 || world.Nodes < 1 || world.ProcessesPerNode < 1 || world.WorldSize/world.ProcessesPerNode != world.Nodes || world.WorldSize%world.ProcessesPerNode != 0 || world.NodeRank < 0 || world.NodeRank >= world.Nodes {
		return zero, fmt.Errorf("invalid resolve world shape")
	}

	req := ResolveRequest{Kind: "resolve", Protocol: Protocol, Architecture: a, Parameters: Parameters{p}, Data: data, World: world}
	actual, err := c.resolve(ctx, req)
	if err != nil {
		return zero, err
	}
	req.World.World = applaunch.World{Nodes: 1, ProcessesPerNode: 1, WorldSize: 1}
	single, err := c.resolve(ctx, req)
	if err != nil {
		return zero, fmt.Errorf("single-process resolve: %w", err)
	}
	if actual.ParametersSHA256 != single.ParametersSHA256 {
		return zero, fmt.Errorf("resolved trainer parameters change with world shape")
	}
	return actual, nil
}
func (c *Client) resolve(ctx context.Context, req ResolveRequest) (Resolved, error) {
	var result Resolved
	var frame resolvedFrame
	if err := c.command(ctx, "resolve", req, &frame); err != nil {
		return result, err
	}
	if frame.Kind != "resolve" || frame.Protocol != Protocol || frame.Parameters.ExternalTrainerParameters == nil {
		return result, fmt.Errorf("resolve requires kind, protocol and parameters")
	}
	if err := frame.Batch.validate(req.Data.GlobalBatchSequences, int64(req.World.WorldSize)); err != nil {
		return result, err
	}
	if err := c.parameters.Validate(frame.Parameters.ExternalTrainerParameters); err != nil {
		return result, err
	}
	if len(frame.Runtime.Frameworks) == 0 || len(frame.Runtime.Devices) == 0 || frame.Runtime.Driver == "" || frame.Runtime.CUDA == "" {
		return result, fmt.Errorf("resolve requires runtime frameworks, devices, driver and cuda")
	}
	for name, version := range frame.Runtime.Frameworks {
		if strings.TrimSpace(name) == "" || strings.TrimSpace(version) == "" {
			return result, fmt.Errorf("resolve runtime requires framework names and versions")
		}
	}
	for _, d := range frame.Runtime.Devices {
		if d.Name == "" || d.Kind == "" || d.MemoryBytes == 0 {
			return result, fmt.Errorf("invalid runtime device")
		}
	}
	result = Resolved{Runtime: frame.Runtime, Parameters: frame.Parameters.ExternalTrainerParameters, ParametersSHA256: digest(frame.Parameters.ExternalTrainerParameters), Batch: frame.Batch}
	return result, nil
}
func (b Batch) validate(global, world int64) error {
	if global <= 0 || world <= 0 || b.WorldSize != world || b.MicroBatchSequences <= 0 || b.AccumulationSteps <= 0 || global%world != 0 || (global/world)%b.MicroBatchSequences != 0 || (global/world)/b.MicroBatchSequences != b.AccumulationSteps {
		return fmt.Errorf("resolve batch mismatch: micro-batch × accumulation × world size must equal global batch")
	}
	return nil
}
func normalize(v map[string]any) (map[string]any, error) {
	if v == nil {
		return nil, fmt.Errorf("parameters/architecture must be objects")
	}
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	err = json.Unmarshal(b, &out)
	return out, err
}
func digest(v any) string { b, _ := json.Marshal(v); return application.Digest(b) }

// rejectNonFiniteTokens recognizes Python JSON's nonstandard numeric literals
// outside strings. Do not mistake diagnostics or quoted values for numbers.
func rejectNonFiniteTokens(b []byte) error {
	for i := 0; i < len(b); {
		if b[i] == '"' {
			i++
			for i < len(b) {
				c := b[i]
				i++
				if c == '\\' && i < len(b) {
					i++
					continue
				}
				if c == '"' {
					break
				}
			}
			continue
		}
		if bytes.ContainsRune([]byte("{}[]:, \t\r\n"), rune(b[i])) {
			i++
			continue
		}
		start := i
		for i < len(b) && !bytes.ContainsRune([]byte("{}[]:, \t\r\n\""), rune(b[i])) {
			i++
		}
		switch string(b[start:i]) {
		case "NaN", "Infinity", "-Infinity":
			return &training.WorkerError{Class: training.WorkerErrorNumericalIntegrity, Message: "non-finite numeric token in trainer frame"}
		}
	}
	return nil
}

func strict(b []byte, v any) error {
	if err := rejectNonFiniteTokens(b); err != nil {
		return err
	}
	if err := required(b, reflect.TypeOf(v).Elem()); err != nil {
		return err
	}
	d := json.NewDecoder(bytes.NewReader(b))
	d.DisallowUnknownFields()
	if err := d.Decode(v); err != nil {
		return err
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("trailing JSON")
	}
	return nil
}
func write(w io.Writer, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if len(b)+1 >= FrameLimit {
		return fmt.Errorf("protocol frame exceeds %d bytes", FrameLimit)
	}
	_, err = w.Write(append(b, '\n'))
	return err
}
func scanner(r io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 4096), FrameLimit)
	return s
}
func (c *Client) command(ctx context.Context, command string, input, output any) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	r := c.request
	r.Command = command
	r.Args = nil
	p, err := applaunch.Start(ctx, r)
	if err != nil {
		return err
	}
	c.evidence = append(c.evidence, p.Evidence())
	done := make(chan error, 1)
	go func() { err := write(p.Stdin, input); p.Stdin.Close(); done <- err }()
	defer func() { cancel(); p.Stdin.Close(); p.Stdout.Close(); p.Wait(); <-done }()
	s := scanner(p.Stdout)
	if !s.Scan() {
		cancel()
		return errors.Join(fmt.Errorf("%s missing response", command), s.Err(), p.Wait())
	}
	var header struct {
		Kind string `json:"kind"`
	}
	if err = json.Unmarshal(s.Bytes(), &header); err != nil {
		return err
	}
	if header.Kind == "error" {
		return decodeError(s.Bytes())
	}
	if err = strict(s.Bytes(), output); err != nil {
		return fmt.Errorf("%s: %w", command, err)
	}
	if s.Scan() {
		return fmt.Errorf("%s emitted extra response", command)
	}
	if err = s.Err(); err != nil {
		return err
	}
	// Keep the result for deferred collection while still checking write errors.
	err = <-done
	done <- err
	return errors.Join(err, p.Wait())
}
func decodeError(b []byte) error {
	var f struct {
		Kind       string `json:"kind"`
		Protocol   int    `json:"protocol"`
		Error      string `json:"error"`
		ErrorClass string `json:"error_class"`
	}
	if err := strict(b, &f); err != nil {
		return err
	}
	if f.Protocol != Protocol || f.Error == "" || f.ErrorClass == "" {
		return fmt.Errorf("error frame requires protocol, error and error_class")
	}
	return &training.WorkerError{Message: f.Error, Class: f.ErrorClass}
}

// required distinguishes absent/null required fields from valid zero values.
func required(raw json.RawMessage, t reflect.Type) error {
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t == reflect.TypeOf(json.RawMessage{}) {
		return nil
	}
	if t.Kind() == reflect.Slice {
		var items []json.RawMessage
		if err := json.Unmarshal(raw, &items); err != nil {
			return err
		}
		for _, item := range items {
			if err := required(item, t.Elem()); err != nil {
				return err
			}
		}
		return nil
	}
	if t.Kind() != reflect.Struct {
		return nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return err
	}
	for i := 0; i < t.NumField(); i++ {
		f := t.Field(i)
		tag := f.Tag.Get("json")
		if f.Anonymous && tag == "" {
			if err := required(raw, f.Type); err != nil {
				return err
			}
			continue
		}
		name, opts, _ := strings.Cut(tag, ",")
		if name == "-" {
			continue
		}
		if name == "" {
			name = f.Name
		}
		v, ok := obj[name]
		if !ok || bytes.Equal(v, []byte("null")) {
			if !strings.Contains(opts, "omitempty") {
				return fmt.Errorf("missing required field %s", name)
			}
			continue
		}
		if err := required(v, f.Type); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}

// SchemaHashes are portable identity inputs; resolve host facts are run-only.
func (c *Client) SchemaHashes() map[string]string {
	return map[string]string{"architecture": c.architecture.SHA256(), "parameters": c.parameters.SHA256()}
}
