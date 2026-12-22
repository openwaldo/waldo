// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

// Package tokenizerapp implements the long-lived tokenizer protocol 1 codec.
package tokenizerapp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"sync"

	"github.com/openwaldo/waldo/internal/model/applaunch"
	"github.com/openwaldo/waldo/internal/model/application"
	"github.com/openwaldo/waldo/internal/training"
)

const FrameLimit = 16 << 20

type Facts = application.TokenizerFacts

type Codec struct {
	mu       sync.Mutex
	process  *applaunch.Process
	cancel   context.CancelFunc
	scanner  *bufio.Scanner
	facts    Facts
	sequence uint64
	err      error
	closed   bool
	Runtime  map[string]string
}

type request struct {
	Kind          string          `json:"kind"`
	Protocol      int             `json:"protocol"`
	ID            uint64          `json:"id"`
	Configuration *map[string]any `json:"configuration,omitempty"`
	Text          string          `json:"text,omitempty"`
	Tokens        []int           `json:"tokens,omitempty"`
}
type response struct {
	Kind       string            `json:"kind"`
	Protocol   int               `json:"protocol"`
	ID         uint64            `json:"id"`
	Tokens     []int             `json:"tokens,omitempty"`
	Text       *string           `json:"text,omitempty"`
	Runtime    map[string]string `json:"runtime,omitempty"`
	Error      string            `json:"error,omitempty"`
	ErrorClass string            `json:"error_class,omitempty"`
}

func Open(ctx context.Context, r applaunch.Request, configuration map[string]any) (*Codec, error) {
	if err := r.Source.Manifest.Validate("waldo-tokenizer"); err != nil {
		return nil, err
	}
	facts := *r.Source.Manifest.Tokenizer
	if err := facts.Validate(); err != nil {
		return nil, err
	}
	schema, err := r.Source.LoadSchema(r.Source.Manifest.Schemas.Configuration, false)
	if err != nil {
		return nil, err
	}
	if err = schema.Validate(configuration); err != nil {
		return nil, fmt.Errorf("tokenizer configuration: %w", err)
	}
	ctx, cancel := context.WithCancel(ctx)
	r.Command = "serve"
	p, err := applaunch.Start(ctx, r)
	if err != nil {
		cancel()
		return nil, err
	}
	c := &Codec{process: p, cancel: cancel, facts: facts, scanner: bufio.NewScanner(p.Stdout)}
	c.scanner.Buffer(make([]byte, 4096), FrameLimit)
	reply := c.exchange(request{Kind: "serve", Configuration: &configuration})
	if c.err == nil && len(reply.Runtime) == 0 {
		c.fail(fmt.Errorf("tokenizer handshake requires runtime evidence"))
	}
	if c.err != nil {
		err = c.err
		c.Close()
		return nil, err
	}
	c.Runtime = reply.Runtime
	return c, nil
}
func (c *Codec) fail(err error) {
	if c.err == nil {
		c.err = fmt.Errorf("tokenizer codec: %w", err)
		c.cancel()
	}
}
func (c *Codec) exchange(r request) response {
	var out response
	if c.err != nil {
		return out
	}
	if c.closed {
		c.fail(fmt.Errorf("codec is closed"))
		return out
	}
	c.sequence++
	r.Protocol = 1
	r.ID = c.sequence
	raw, err := json.Marshal(r)
	if err == nil && len(raw)+1 > FrameLimit {
		err = fmt.Errorf("request exceeds frame limit")
	}
	if err == nil {
		_, err = c.process.Stdin.Write(append(raw, '\n'))
	}
	if err != nil {
		c.fail(err)
		return out
	}
	if !c.scanner.Scan() {
		err = c.scanner.Err()
		if err == nil {
			err = fmt.Errorf("unexpected EOF")
		}
		c.fail(err)
		return out
	}
	decoder := json.NewDecoder(bytes.NewReader(c.scanner.Bytes()))
	decoder.DisallowUnknownFields()
	if err = decoder.Decode(&out); err != nil {
		c.fail(err)
		return out
	}
	var extra any
	if decoder.Decode(&extra) != io.EOF {
		c.fail(fmt.Errorf("expected one JSON object per frame"))
		return out
	}
	if out.Protocol != 1 || out.ID != r.ID {
		c.fail(fmt.Errorf("response protocol or request ID mismatch"))
		return out
	}
	if out.Kind == "error" {
		c.fail(fmt.Errorf("%s: %s", out.ErrorClass, out.Error))
		return out
	}
	if out.Kind != r.Kind {
		c.fail(fmt.Errorf("unexpected response kind %q", out.Kind))
		return out
	}
	switch r.Kind {
	case "serve":
		if out.Tokens != nil || out.Text != nil {
			c.fail(fmt.Errorf("invalid handshake payload"))
		}
	case "encode":
		if out.Tokens == nil || out.Text != nil || out.Runtime != nil {
			c.fail(fmt.Errorf("invalid encode payload"))
		}
		for _, id := range out.Tokens {
			if id < 0 || id >= c.facts.VocabularySize {
				c.fail(fmt.Errorf("token ID outside vocabulary"))
				break
			}
		}
	case "decode":
		if out.Text == nil || out.Tokens != nil || out.Runtime != nil {
			c.fail(fmt.Errorf("invalid decode payload"))
		}
	}
	if out.Error != "" || out.ErrorClass != "" {
		c.fail(fmt.Errorf("unexpected error fields"))
	}
	return out
}
func (c *Codec) Encode(text string) []int {
	c.mu.Lock()
	defer c.mu.Unlock()
	r := c.exchange(request{Kind: "encode", Text: text})
	if c.err != nil {
		return nil
	}
	return r.Tokens
}
func (c *Codec) Count(text string) int { return len(c.Encode(text)) }
func (c *Codec) Decode(tokens []int) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, id := range tokens {
		if id < 0 || id >= c.facts.VocabularySize {
			c.fail(fmt.Errorf("decode token outside vocabulary"))
			return ""
		}
	}
	r := c.exchange(request{Kind: "decode", Tokens: tokens})
	if c.err != nil {
		return ""
	}
	return *r.Text
}
func (c *Codec) Err() error { c.mu.Lock(); defer c.mu.Unlock(); return c.err }
func (c *Codec) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.closed {
		c.closed = true
		c.cancel()
		c.process.Stdin.Close()
		c.process.Wait()
		c.process.Stdout.Close()
	}
	return c.err
}
func (c *Codec) Spec(revision string) training.TokenizerSpec {
	f := c.facts
	return training.TokenizerSpec{Name: f.Name, Revision: revision, VocabularySize: f.VocabularySize, PadID: f.SpecialTokens["pad"], BOSID: f.SpecialTokens["bos"], EOSID: f.SpecialTokens["eos"]}
}
