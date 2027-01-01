// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"context"
	"io"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/inference"
	"github.com/openwaldo/waldo/internal/model"
	"github.com/openwaldo/waldo/internal/tokenizer"
	"github.com/openwaldo/waldo/internal/training"
)

func TestParseModelChatSupportsOneShotGenerationOptions(t *testing.T) {
	context, args, err := parseCobraCommand(t, []string{"model", "chat"}, []string{"foo", "hello world", "--max-tokens", "12", "--temperature", "0", "--top-p", "1", "--seed", "9", "--run-id", "run1", "--checkpoint-step", "10", "--raw"})
	if err != nil {
		t.Fatal(err)
	}
	name, prompt, options, runID, checkpointStep, raw, err := cobraModelChatOptions(context, args)
	if err != nil {
		t.Fatal(err)
	}
	if name != "foo" || prompt == nil || *prompt != "hello world" || options.MaxTokens != 12 || options.Temperature != 0 || options.TopP != 1 || options.Seed == nil || *options.Seed != 9 || runID != "run1" || checkpointStep != 10 || !raw {
		t.Fatalf("name = %q, prompt = %v, options = %+v, run = %q, checkpoint = %d, raw = %t", name, prompt, options, runID, checkpointStep, raw)
	}
	context, args, err = parseCobraCommand(t, []string{"model", "chat"}, []string{"foo", "--temperature", "-1"})
	if _, _, _, _, _, _, err := cobraModelChatOptions(context, args); err == nil {
		t.Fatal("negative temperature accepted")
	}
	context, args, err = parseCobraCommand(t, []string{"model", "chat"}, []string{"foo", "--top-p", "NaN"})
	if _, _, _, _, _, _, err := cobraModelChatOptions(context, args); err == nil {
		t.Fatal("NaN top-p accepted")
	}
	context, args, err = parseCobraCommand(t, []string{"model", "chat"}, []string{"foo", "--checkpoint-step", "10"})
	if _, _, _, _, _, _, err := cobraModelChatOptions(context, args); err == nil || !strings.Contains(err.Error(), "requires --run-id") {
		t.Fatalf("checkpoint without run error = %v", err)
	}
}

func TestSelectModelChatRunRequiresCompletedRealRun(t *testing.T) {
	inspection := model.Inspection{Model: model.ModelRecord{Name: "example"}, BOM: model.ModelBOM{
		CurrentRunID: "current",
		Runs: []model.ModelBOMRun{
			{ID: "complete", State: model.RunComplete},
			{ID: "running", State: model.RunRunning},
			{ID: "simulated", State: model.RunComplete, Simulated: true},
			{ID: "interrupted", State: model.RunInterrupted},
		},
	}, Runs: []model.RunRecord{{ID: "complete"}, {ID: "running"}, {ID: "simulated"}, {ID: "interrupted", State: model.RunInterrupted, Progress: &training.Progress{Checkpoints: []training.Checkpoint{{Step: 10}}}}}}
	selected, err := selectModelChatRun(inspection, "complete", 0)
	if err != nil {
		t.Fatal(err)
	}
	if selected.BOM.CurrentRunID != "complete" || inspection.BOM.CurrentRunID != "current" {
		t.Fatalf("selected current run = %q, original = %q", selected.BOM.CurrentRunID, inspection.BOM.CurrentRunID)
	}
	for _, runID := range []string{"running", "simulated", "interrupted", "missing"} {
		if _, err := selectModelChatRun(inspection, runID, 0); err == nil {
			t.Fatalf("run %q accepted", runID)
		}
	}
	if _, err := selectModelChatRun(inspection, "interrupted", 10); err != nil {
		t.Fatalf("explicit checkpoint rejected: %v", err)
	}
	if _, err := selectModelChatRun(inspection, "interrupted", 11); err == nil {
		t.Fatal("missing checkpoint accepted")
	}
}

func TestOneShotChatRendersSafeMarkdownAndReturnsJSON(t *testing.T) {
	opened := inference.Opened{Description: inference.Description{Model: "foo", RunID: "run", CheckpointStep: 10, InterruptedCheckpoint: true}, Session: &chatSession{data: []byte{'A', 0x1b, 0xff}}}
	options := inference.Options{MaxTokens: 3, Temperature: 0, TopP: 1}
	var output bytes.Buffer
	if err := runOneShotChat(Context{Execution: context.Background()}, opened, model.Interaction{}, "hello", options, &output); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(output.String(), "A\\x1b\\xff") {
		t.Fatalf("safe output = %q", output.String())
	}
	output.Reset()
	if err := runOneShotChat(Context{Execution: context.Background(), JSON: true}, opened, model.Interaction{}, "hello", options, &output); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"model": "foo"`, `"checkpoint_step": 10`, `"interrupted_checkpoint": true`, `"prompt": "hello"`, `"finish_reason": "max_tokens"`} {
		if !strings.Contains(output.String(), want) {
			t.Fatalf("JSON = %s", output.String())
		}
	}
}

func TestOneShotChatRendersMarkdownAtTerminalWidth(t *testing.T) {
	previousWidth := terminalOutputWidth
	terminalOutputWidth = func() int { return 60 }
	t.Cleanup(func() { terminalOutputWidth = previousWidth })
	markdown := "## Answer\n\n- first item\n- second item\n\n" + strings.Repeat("wrapped words ", 12)
	opened := inference.Opened{Description: inference.Description{Model: "foo"}, Session: &chatSession{data: []byte(markdown)}}
	var output bytes.Buffer
	if err := runOneShotChat(Context{Execution: context.Background()}, opened, model.Interaction{}, "hello", inference.Options{}, &output); err != nil {
		t.Fatal(err)
	}
	rendered := output.String()
	if !strings.Contains(rendered, "## Answer") || !strings.Contains(rendered, "• first item") || !strings.Contains(rendered, "second item") {
		t.Fatalf("Markdown was not rendered: %q", rendered)
	}
	for _, line := range strings.Split(rendered, "\n") {
		if len([]rune(line)) > 60 {
			t.Fatalf("rendered line exceeds width: %d: %q", len([]rune(line)), line)
		}
	}
}

func TestOneShotChatStreamsMarkdownOnTerminal(t *testing.T) {
	previousLive := terminalMarkdownLive
	terminalMarkdownLive = func(io.Writer) bool { return true }
	t.Cleanup(func() { terminalMarkdownLive = previousLive })
	markdown := "## Answer\n\n- first item\n- second item\n\n" + strings.Repeat("streamed words ", 12)
	opened := inference.Opened{Description: inference.Description{Model: "foo"}, Session: &chatSession{data: []byte(markdown)}}
	var output bytes.Buffer
	if err := runOneShotChat(Context{Execution: context.Background()}, opened, model.Interaction{}, "hello", inference.Options{}, &output); err != nil {
		t.Fatal(err)
	}
	rendered := output.String()
	if !strings.Contains(rendered, "\x1b[") || !strings.Contains(rendered, "• first item") || !strings.Contains(rendered, "streamed words") {
		t.Fatalf("live Markdown output = %q", rendered)
	}
}

func TestSafeTokenWriterNormalizesCRLFAndEscapesLoneCarriageReturn(t *testing.T) {
	var output bytes.Buffer
	renderer := safeTokenWriter{writer: &output}
	for _, piece := range [][]byte{[]byte("first\r"), []byte("\nsecond\r"), []byte("third")} {
		if err := renderer.Write(piece); err != nil {
			t.Fatal(err)
		}
	}
	if err := renderer.Flush(); err != nil {
		t.Fatal(err)
	}
	if output.String() != "first\nsecond\\x0dthird" {
		t.Fatalf("rendered output = %q", output.String())
	}
}

func TestInteractiveChatMaintainsAndClearsContext(t *testing.T) {
	session := &chatSession{data: []byte(" answer")}
	opened := inference.Opened{Description: inference.Description{Model: "foo", Backend: "mlx", ContextTokens: 512}, Session: session}
	previous := modelChatInput
	modelChatInput = strings.NewReader("first\n/clear\nsecond\n/exit\n")
	defer func() { modelChatInput = previous }()
	var output bytes.Buffer
	if err := runInteractiveChat(context.Background(), opened, model.Interaction{}, inference.Options{MaxTokens: 2, Temperature: 0, TopP: 1}, &output); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(output.String(), "raw causal continuation") || len(session.prompts) != 2 || session.prompts[0] != "first" || session.prompts[1] != "second" {
		t.Fatalf("output = %q, prompts = %#v", output.String(), session.prompts)
	}
}

func TestInteractiveConversationFormatsTurnsAndStopsAtNextUser(t *testing.T) {
	session := &chatSession{data: []byte(" First answer\n\nUser: invented turn")}
	opened := inference.Opened{Description: inference.Description{Model: "foo", Backend: "pytorch", ContextTokens: 2048}, Session: session}
	previous := modelChatInput
	modelChatInput = strings.NewReader("first\nsecond\n/exit\n")
	defer func() { modelChatInput = previous }()
	var output bytes.Buffer
	interaction := model.Interaction{Template: model.InteractionUserAssistantV1}
	if err := runInteractiveChat(context.Background(), opened, interaction, inference.Options{MaxTokens: 64, Temperature: 0, TopP: 1}, &output); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(output.String(), "invented turn") || !strings.Contains(output.String(), "user/assistant conversation") {
		t.Fatalf("output = %q", output.String())
	}
	if len(session.prompts) != 2 || session.prompts[0] != "User: first\n\nAssistant:" {
		t.Fatalf("prompts = %#v", session.prompts)
	}
	wantSecond := "User: first\n\nAssistant: First answer\n\nUser: second\n\nAssistant:"
	if session.prompts[1] != wantSecond {
		t.Fatalf("second prompt = %q, want %q", session.prompts[1], wantSecond)
	}
}

func TestInteractiveChatKeepsHistoryThatFitsBPEContext(t *testing.T) {
	first := "code 742" + strings.Repeat(" river", 32)
	artifact, err := tokenizer.TrainByteBPE([]tokenizer.Sample{{ID: "one", Text: first}}, 300, 1024, strings.Repeat("a", 64))
	if err != nil {
		t.Fatal(err)
	}
	codec, err := artifact.Codec()
	if err != nil {
		t.Fatal(err)
	}
	previous := modelChatInput
	t.Cleanup(func() { modelChatInput = previous })
	for _, template := range []string{"", model.InteractionUserAssistantV1, model.InteractionChatMLV1} {
		interaction := model.Interaction{Template: template}
		history := interaction.CompleteTurn(interaction.Prompt("", first), " ok")
		want := interaction.Prompt(history, "code?")
		limit := codec.Count(want) + 4
		if len(history) <= limit {
			t.Fatalf("fixture for %q does not distinguish bytes from tokens", template)
		}
		modelChatInput = strings.NewReader(first + "\ncode?\n/exit\n")
		session := &chatSession{data: []byte(" ok")}
		opened := inference.Opened{Description: inference.Description{ContextTokens: limit}, Session: session, Codec: codec}
		if err := runInteractiveChat(context.Background(), opened, interaction, inference.Options{MaxTokens: 4, TopP: 1}, io.Discard); err != nil {
			t.Fatal(err)
		}
		if len(session.prompts) != 2 || session.prompts[1] != want {
			t.Errorf("template %q lost history within %d tokens: %q", template, limit, session.prompts)
		}
	}
}

func TestBoundChatHistoryUsesByteTokenizerContext(t *testing.T) {
	codec, err := training.ResolveTokenizerCodec("byte")
	if err != nil {
		t.Fatal(err)
	}
	if got := boundChatHistory("123456789", 4, codec); got != "6789" {
		t.Fatalf("bounded history = %q", got)
	}
	if got := boundChatHistory("a中bc", 4, codec); got != "bc" {
		t.Fatalf("history split inside a UTF-8 character = %q", got)
	}
}

func TestBoundChatHistoryRechecksBPEAfterTruncation(t *testing.T) {
	// The BPE encoder splits runs into 64-byte chunks. Keeping one "z"
	// moves the chunk boundary when the suffix is encoded again.
	run := strings.Repeat("a", 64)
	artifact, err := tokenizer.TrainByteBPE([]tokenizer.Sample{{ID: "one", Text: run + run}}, 265, 128, strings.Repeat("a", 64))
	if err != nil {
		t.Fatal(err)
	}
	codec, err := artifact.Codec()
	if err != nil {
		t.Fatal(err)
	}
	tail := "." + strings.Repeat("b", 61)
	history := strings.Repeat("z", 64) + run + tail
	ids := codec.Encode(history)
	if codec.Count(codec.Decode(ids[len(ids)-64:])) <= 64 {
		t.Fatal("fixture must expand when re-encoded")
	}
	if got := boundChatHistory(history, 64, codec); got != run+tail {
		t.Fatalf("bounded history = %q, want %q", got, run+tail)
	}
}

type chatSession struct {
	data    []byte
	prompts []string
}

func (session *chatSession) Generate(_ context.Context, prompt string, _ inference.Options, emit func(inference.Token) error) (inference.Result, error) {
	session.prompts = append(session.prompts, prompt)
	for _, value := range session.data {
		if emit != nil {
			if err := emit(inference.Token{Bytes: []byte{value}}); err != nil {
				return inference.Result{}, err
			}
		}
	}
	return inference.Result{Text: strings.ToValidUTF8(string(session.data), "�"), Tokens: len(session.data), FinishReason: "max_tokens", DurationMS: 1}, nil
}

func (*chatSession) Close() error { return nil }

func TestPromptsChatAnswersEachLineAsOneShotJSON(t *testing.T) {
	session := &chatSession{data: []byte("ok")}
	opened := inference.Opened{Description: inference.Description{Model: "foo"}, Session: session}
	previous := modelChatInput
	modelChatInput = strings.NewReader("\"first\"\n\n\"second line\\nwith a break\"\n")
	defer func() { modelChatInput = previous }()
	var output bytes.Buffer
	if err := runPromptsChat(Context{Execution: context.Background(), JSON: true}, opened, model.Interaction{}, inference.Options{MaxTokens: 2, Temperature: 0, TopP: 1}, &output); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(output.String()), "\n")
	if len(lines) != 2 || len(session.prompts) != 2 || session.prompts[1] != "second line\nwith a break" || !strings.Contains(lines[0], `"prompt":"first"`) {
		t.Fatalf("lines = %q, prompts = %#v", lines, session.prompts)
	}
	for input, want := range map[string]string{"\"ok\"\nnot json\n": "line 2", "null\n": "line 1"} {
		modelChatInput = strings.NewReader(input)
		if err := runPromptsChat(Context{Execution: context.Background(), JSON: true}, opened, model.Interaction{}, inference.Options{MaxTokens: 2, Temperature: 0, TopP: 1}, &output); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("%q: error %v, want %s", input, err, want)
		}
	}
}
