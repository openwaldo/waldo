// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0

package trainerapp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/openwaldo/waldo/internal/model/applaunch"
)

// Evaluate scores supplied weights on WALDO's pinned held-out stream at step zero.
func (c *Client) Evaluate(ctx context.Context, b Begin, records []EvaluationRecord) (Evaluation, error) {
	var zero Evaluation
	if b.Initialization == nil || b.Resume != nil || b.EvaluationSet.Records < 1 {
		return zero, fmt.Errorf("evaluate requires initial weights, held-out records and no resume")
	}
	if err := c.validateBegin(b); err != nil {
		return zero, err
	}
	if err := validateEvaluationRecords(b, records); err != nil {
		return zero, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	request := c.request
	request.Command = "evaluate"
	process, err := applaunch.Start(ctx, request)
	if err != nil {
		return zero, err
	}
	c.evidence = append(c.evidence, process.Evidence())
	sent := make(chan error, 1)
	go func() {
		err := write(process.Stdin, inputFrame{Kind: "begin", Protocol: Protocol, Begin: &b})
		for _, r := range records {
			if err != nil {
				break
			}
			err = write(process.Stdin, inputFrame{Kind: "evaluation_record", Protocol: Protocol, Record: r})
		}
		if err == nil {
			err = write(process.Stdin, inputFrame{Kind: "end", Protocol: Protocol})
		}
		process.Stdin.Close()
		sent <- err
	}()
	defer func() { cancel(); process.Stdin.Close(); process.Stdout.Close(); process.Wait(); <-sent }()
	scan := scanner(process.Stdout)
	if !scan.Scan() {
		return zero, errors.Join(fmt.Errorf("evaluate missing response"), scan.Err())
	}
	var header struct {
		Kind string `json:"kind"`
	}
	if err := json.Unmarshal(scan.Bytes(), &header); err != nil {
		return zero, err
	}
	if header.Kind == "error" {
		return zero, decodeError(scan.Bytes())
	}
	var frame struct {
		Kind       string     `json:"kind"`
		Protocol   int        `json:"protocol"`
		Evaluation Evaluation `json:"evaluation"`
	}
	if err := strict(scan.Bytes(), &frame); err != nil {
		return zero, err
	}
	if frame.Kind != "evaluate" || frame.Protocol != Protocol || frame.Evaluation.Step != 0 || frame.Evaluation.Tokens != 0 {
		return zero, fmt.Errorf("evaluate requires protocol 1 and step-zero metrics")
	}
	if err := validateEvaluation(frame.Evaluation, b); err != nil {
		return zero, err
	}
	if scan.Scan() {
		return zero, fmt.Errorf("evaluate emitted extra frame")
	}
	if err := scan.Err(); err != nil {
		return zero, err
	}
	err = <-sent
	sent <- err
	if err = errors.Join(err, process.Wait()); err != nil {
		return zero, err
	}
	return frame.Evaluation, nil
}
