// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package training

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestSingleNodeResumeUsesPreparedCacheAndSeeks(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 3, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	tokens := make([]int, 24)
	for index := range tokens {
		tokens[index] = index + 10
	}
	record := Record{ID: "one", Tokens: tokens, LossMask: make([]bool, len(tokens)+1), Corpus: "corpus"}
	for index := range record.LossMask {
		record.LossMask[index] = true
	}
	events := make(chan Event, 8)
	request := Request{
		RunBOMSHA256: strings.Repeat("f", 64), Parameters: parameters,
		Parallelism:            Parallelism{DataPlane: DataPlaneLocal},
		Records:                staticRecordSource{record},
		PreparedCacheDirectory: t.TempDir(), PreparedCacheMaxBytes: 1 << 20,
		Report: func(event Event) { events <- event },
	}
	begin := workerBeginFromRequest(request)
	if begin.Parallelism.WorldSize != 0 || begin.Parallelism.GPUsPerNode != 0 {
		t.Fatalf("single-node parallelism = %+v, want default topology", begin.Parallelism)
	}
	foreground, stopFresh, err := startPreparedCacheBuilder(context.Background(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	if foreground.PreparedCacheDirectory != "" || foreground.PreparedIdentity != "" {
		t.Fatalf("single-node fresh run did not start the parallel prepared cache builder: %+v", foreground)
	}
	var fresh bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &fresh, foreground, request.Records, nil); err != nil {
		stopFresh()
		t.Fatal(err)
	}
	if strings.Contains(fresh.String(), `"kind":"record"`) || !strings.Contains(fresh.String(), `"kind":"sequence"`) {
		stopFresh()
		t.Fatalf("single-node fresh stream did not use prepared sequences: %s", fresh.String())
	}
	persisted := false
	deadline := time.After(5 * time.Second)
	for !persisted {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "persisted and indexed") {
				persisted = true
			}
		case <-deadline:
			stopFresh()
			t.Fatal("single-node parallel prepared cache did not complete")
		}
	}
	stopFresh()
	ready, err := preparedCacheReady(begin)
	if err != nil || !ready {
		t.Fatalf("single-node prepared cache ready=%t err=%v", ready, err)
	}
	begin.Resume = &WorkerResume{Step: 2}
	request.Resume = &ResumePoint{Step: 2}
	foreground, stop, err := startPreparedCacheBuilder(context.Background(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	seeking := false
	for !seeking {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "seeking directly") {
				seeking = true
			}
		case <-time.After(2 * time.Second):
			t.Fatal("single-node resume did not report seeking directly on the prepared stream")
		}
	}
	var resumed bytes.Buffer
	if err := WriteWorkerInput(context.Background(), &resumed, foreground, refusingRecordSource{}, nil); err != nil {
		t.Fatalf("single-node resume reopened the record stream: %v", err)
	}
	decoder := json.NewDecoder(bytes.NewReader(resumed.Bytes()))
	var ordinals []int64
	boundaries := 0
	for {
		var frame WorkerInputFrame
		if err := decoder.Decode(&frame); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			t.Fatal(err)
		}
		switch frame.Kind {
		case "sequence":
			ordinals = append(ordinals, frame.Sequence.Ordinal)
		case "micro_batch_end":
			boundaries++
		case "record":
			t.Fatal("single-node resume streamed a full record frame")
		}
	}
	if len(ordinals) != 4 || ordinals[0] != 8 || ordinals[3] != 11 || boundaries != 1 {
		t.Fatalf("single-node resumed stream ordinals=%v boundaries=%d", ordinals, boundaries)
	}
	assertPreparedStreamClearsWorkerReplay(t)
}

func TestPreparedSequenceHandlersEnforceStrictOrdinalOrder(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not available")
	}
	directory := t.TempDir()
	pytorchPath := filepath.Join(directory, "pytorch.py")
	mlxPath := filepath.Join(directory, "mlx.py")
	scriptPath := filepath.Join(directory, "check_ordinals.py")
	if err := os.WriteFile(pytorchPath, pyTorchWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mlxPath, mlxWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(scriptPath, []byte(workerPreparedOrdinalCheck), 0o600); err != nil {
		t.Fatal(err)
	}
	output, err := exec.Command(python, scriptPath, pytorchPath, mlxPath).CombinedOutput()
	if err != nil {
		t.Fatalf("worker prepared-ordinal check: %v\n%s", err, output)
	}
}

const workerPreparedOrdinalCheck = `import ast
import os
import sys


def trainer_method(path, name):
    with open(path, encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
    method = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"os": os}
    exec(compile(module, path, "exec"), namespace)
    return namespace[name]


class RateWindow:
    def restart(self):
        pass


class Tokenizer:
    pad_id = 0


class Fake:
    batch_size = 2
    sequence_length = 4
    tokenizer = Tokenizer()

    def __init__(self):
        self.distributed = False
        self.rank = 0
        self.world_size = 1
        self.batch = []
        self.replay_micro_batches = 0
        self.replay_total_micro_batches = 0
        self.next_prepared_ordinal = 0
        self.rate_window = RateWindow()

    def train_batch(self):
        pass


def sequence(ordinal):
    return {"ordinal": ordinal, "tokens": [1, 2, 3, 4, 5], "loss_mask": [True, True, True, True], "consumption": {"corpus": 4}}


def expect_rejected(add, first, second, worker, label):
    fake = Fake()
    add(fake, sequence(first))
    try:
        add(fake, sequence(second))
    except ValueError as error:
        if "ordinal" not in str(error).lower():
            raise AssertionError(f"{worker} {label}: error does not identify the ordinal: {error}")
        return
    raise AssertionError(f"{worker} {label}: ordinal {second} was accepted after {first}")


def check(path, worker):
    add = trainer_method(path, "add_prepared_sequence")
    gap = Fake()
    add(gap, sequence(8))
    add(gap, sequence(10))
    try:
        add(gap, sequence(9))
    except ValueError:
        pass
    else:
        raise AssertionError(f"{worker}: ordinal 9 was accepted after 10")
    expect_rejected(add, 8, 8, worker, "duplicate")
    expect_rejected(add, 8, 7, worker, "out-of-order")


check(sys.argv[1], "pytorch")
check(sys.argv[2], "mlx")
print("ok")
`

func TestSingleNodeByteTokenizerTextRecordUsesPreparedStream(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 3, BatchSize: 4, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	text := "abcdefghijklmnopqrstuvwx"
	if len(text) != 24 {
		t.Fatalf("fixture text length = %d, want 24", len(text))
	}
	record := Record{ID: "one", Text: text, Corpus: "corpus"}
	if len(record.Tokens) != 0 || len(record.LossMask) != 0 {
		t.Fatal("fixture must rely on tokenization instead of pre-populated tokens")
	}
	directory := t.TempDir()
	worker := filepath.Join(directory, "prepared-worker")
	script := `#!/bin/sh
cat > "$1"
marker="$2"
attempt=0
while [ ! -f "$marker" ] && [ "$attempt" -lt 100 ]; do
  sleep 0.05
  attempt=$((attempt + 1))
done
printf '%s\n' '{"kind":"event","schema":1,"event":{"kind":"progress","message":"step 1","step":1,"tokens":8}}'
printf '%s\n' '{"kind":"complete","schema":1,"observation":{"simulated":false,"steps":3,"consumed_tokens":72,"artifacts":[]}}'
`
	if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(directory, "cache-settled")
	request := Request{
		RunBOMSHA256: strings.Repeat("f", 64), Parameters: parameters,
		Parallelism:            Parallelism{DataPlane: DataPlaneLocal},
		Records:                staticRecordSource{record},
		ArtifactDirectory:      t.TempDir(),
		PreparedCacheDirectory: t.TempDir(), PreparedCacheMaxBytes: 1 << 20,
		Report: func(event Event) {
			if strings.Contains(event.Message, "persisted and indexed") || strings.Contains(event.Message, "prepared resume cache unavailable") {
				_ = os.WriteFile(marker, []byte("settled"), 0o600)
			}
		},
	}
	freshTranscript := filepath.Join(directory, "fresh.ndjson")
	observation, err := runWorkerCommand(context.Background(), "test", exec.Command(worker, freshTranscript, marker), request)
	if err != nil {
		t.Fatalf("fresh single-node byte-tokenizer run failed: %v", err)
	}
	if observation.Steps != 3 {
		t.Fatalf("fresh observation = %+v", observation)
	}
	fresh, freshBoundaries, freshRecords := summarizePreparedTranscript(t, freshTranscript)
	if len(fresh) != 12 || freshRecords != 0 || freshBoundaries != 3 {
		t.Fatalf("fresh stream sequences=%d record frames=%d boundaries=%d, want 12/0/3", len(fresh), freshRecords, freshBoundaries)
	}
	for index, sequence := range fresh {
		if sequence.Ordinal != int64(index) {
			t.Fatalf("fresh sequence %d has ordinal %d", index, sequence.Ordinal)
		}
	}
	if !reflect.DeepEqual(fresh[0].Tokens, []int{100, 101, 102}) || !reflect.DeepEqual(fresh[0].LossMask, []bool{true, true}) {
		t.Fatalf("fresh first sequence = %+v, want byte-tokenized abc", fresh[0])
	}
	if !reflect.DeepEqual(fresh[11].Tokens, []int{122, 123, 2}) || !reflect.DeepEqual(fresh[11].LossMask, []bool{true, true}) {
		t.Fatalf("fresh last sequence = %+v, want trailing bytes and EOS", fresh[11])
	}
	ready, err := preparedCacheReady(workerBeginFromRequest(request))
	if err != nil || !ready {
		t.Fatalf("fresh prepared cache ready=%t err=%v", ready, err)
	}
	request.Resume = &ResumePoint{Step: 2}
	seeking := false
	request.Report = func(event Event) {
		if strings.Contains(event.Message, "seeking directly") {
			seeking = true
		}
	}
	resumeTranscript := filepath.Join(directory, "resume.ndjson")
	observation, err = runWorkerCommand(context.Background(), "test", exec.Command(worker, resumeTranscript, marker), request)
	if err != nil {
		t.Fatalf("resumed single-node byte-tokenizer run failed: %v", err)
	}
	if observation.Steps != 3 {
		t.Fatalf("resumed observation = %+v", observation)
	}
	if !seeking {
		t.Fatal("resumed run did not seek directly to the prepared stream boundary")
	}
	resumed, resumedBoundaries, resumedRecords := summarizePreparedTranscript(t, resumeTranscript)
	if len(resumed) != 4 || resumedRecords != 0 || resumedBoundaries != 1 {
		t.Fatalf("resumed stream sequences=%d record frames=%d boundaries=%d, want 4/0/1", len(resumed), resumedRecords, resumedBoundaries)
	}
	for index, sequence := range resumed {
		want := int64(index + 8)
		if sequence.Ordinal != want {
			t.Fatalf("resumed sequence %d has ordinal %d, want %d", index, sequence.Ordinal, want)
		}
		if !reflect.DeepEqual(sequence.Tokens, fresh[index+8].Tokens) || !reflect.DeepEqual(sequence.LossMask, fresh[index+8].LossMask) {
			t.Fatalf("resumed sequence %d differs from fresh sequence: %+v vs %+v", sequence.Ordinal, sequence, fresh[index+8])
		}
	}
}

func summarizePreparedTranscript(t *testing.T, path string) ([]PreparedSequence, int, int) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	sequences := []PreparedSequence{}
	boundaries, records, ended := 0, 0, false
	for {
		var frame WorkerInputFrame
		if err := decoder.Decode(&frame); err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			t.Fatal(err)
		}
		switch frame.Kind {
		case "sequence":
			if frame.Sequence == nil {
				t.Fatal("prepared stream sequence frame has no sequence")
			}
			sequences = append(sequences, *frame.Sequence)
		case "micro_batch_end":
			boundaries++
		case "record":
			records++
		case "end":
			ended = true
		}
	}
	if !ended {
		t.Fatal("prepared stream did not terminate with an end frame")
	}
	return sequences, boundaries, records
}

const workerPreparedStreamCheck = `import ast
import os
import sys


def trainer_methods(path, names):
    with open(path, encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
    methods = {node.name: node for node in trainer.body if isinstance(node, ast.FunctionDef)}
    module = ast.Module(body=[methods[name] for name in names], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"os": os}
    exec(compile(module, path, "exec"), namespace)
    return namespace


class RateWindow:
    def __init__(self):
        self.restarts = 0

    def restart(self):
        self.restarts += 1


class Tokenizer:
    pad_id = 0


class Fake:
    batch_size = 2
    sequence_length = 4
    tokenizer = Tokenizer()

    def __init__(self, distributed):
        self.distributed = distributed
        self.rank = 0
        self.world_size = 1
        self.batch = []
        self.replay_micro_batches = 14
        self.next_prepared_ordinal = 0
        self.rate_window = RateWindow()
        self.train_calls = 0

    def train_batch(self, final=False):
        self.train_calls += 1
        self.batch = []


def check_worker(path, worker, distributed):
    namespace = trainer_methods(path, ("add_prepared_sequence", "finish_prepared_micro_batch"))
    add = namespace["add_prepared_sequence"]
    finish = namespace["finish_prepared_micro_batch"]
    fake = Fake(distributed)
    if worker == "pytorch":
        fake.replay_total_micro_batches = 14
    first = {"ordinal": 8, "tokens": [1, 2, 3, 4, 5], "loss_mask": [True, False, True, True], "consumption": {"corpus": 3}}
    second = {"ordinal": 9, "tokens": [6, 7, 8, 9, 10], "loss_mask": [True, True, True, True], "consumption": {"corpus": 4}}
    add(fake, first)
    if fake.replay_micro_batches != 0 or fake.rate_window.restarts != 1:
        raise AssertionError(f"{worker}: prepared stream did not clear checkpoint replay")
    if worker == "pytorch" and fake.replay_total_micro_batches != 0:
        raise AssertionError("pytorch: prepared stream kept the replay total")
    add(fake, second)
    if len(fake.batch) != 2:
        raise AssertionError(f"{worker}: prepared sequences were not batched")
    finish(fake)
    if fake.train_calls != 1:
        raise AssertionError(f"{worker}: prepared micro-batch boundary did not train")
    if fake.batch:
        raise AssertionError(f"{worker}: prepared micro-batch boundary left sequences buffered")


check_worker(sys.argv[1], "pytorch", False)
check_worker(sys.argv[2], "mlx", True)
print("ok")
`

func assertPreparedStreamClearsWorkerReplay(t *testing.T) {
	t.Helper()
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not available")
	}
	directory := t.TempDir()
	pytorchPath := filepath.Join(directory, "pytorch.py")
	mlxPath := filepath.Join(directory, "mlx.py")
	scriptPath := filepath.Join(directory, "check_workers.py")
	if err := os.WriteFile(pytorchPath, pyTorchWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(mlxPath, mlxWorker, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(scriptPath, []byte(workerPreparedStreamCheck), 0o600); err != nil {
		t.Fatal(err)
	}
	output, err := exec.Command(python, scriptPath, pytorchPath, mlxPath).CombinedOutput()
	if err != nil {
		t.Fatalf("worker prepared-stream check: %v\n%s", err, output)
	}
}

func TestPreparedCacheBuildsInParallelWithFreshTraining(t *testing.T) {
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 2, SequenceLength: 2, LearningRate: 0.001})
	if err != nil {
		t.Fatal(err)
	}
	events := make(chan Event, 4)
	request := Request{
		RunBOMSHA256: strings.Repeat("a", 64), Parameters: parameters,
		Parallelism:            Parallelism{WorldSize: 2, GPUsPerNode: 1, DataPlane: DataPlaneNodeLocal},
		Records:                sliceRecordSource{{ID: "one", Tokens: []int{10, 11, 12, 13}, LossMask: []bool{true, true, true, true, true}, Corpus: "corpus"}},
		PreparedCacheDirectory: t.TempDir(), PreparedCacheMaxBytes: 1 << 20,
		Report: func(event Event) { events <- event },
	}
	begin := workerBeginFromRequest(request)
	foreground, stop, err := startPreparedCacheBuilder(context.Background(), request, begin)
	if err != nil {
		t.Fatal(err)
	}
	defer stop()
	if foreground.PreparedCacheDirectory != "" || begin.PreparedCacheDirectory == "" {
		t.Fatalf("foreground cache=%q, background cache=%q", foreground.PreparedCacheDirectory, begin.PreparedCacheDirectory)
	}
	deadline := time.After(5 * time.Second)
	for {
		select {
		case event := <-events:
			if strings.Contains(event.Message, "persisted and indexed") {
				ready, err := preparedCacheReady(begin)
				if err != nil || !ready {
					t.Fatalf("prepared cache ready=%t err=%v", ready, err)
				}
				return
			}
		case <-deadline:
			t.Fatal("parallel prepared cache did not complete")
		}
	}
}

func TestWorkerCancellationRemainsContextCancellation(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	command := exec.CommandContext(ctx, os.Args[0], "-test.run=TestWorkerCancellationHelper")
	command.Env = append(os.Environ(), "WALDO_WORKER_CANCELLATION_HELPER=1")
	_, err := runWorkerCommand(ctx, "test", command, Request{
		ArtifactDirectory: t.TempDir(),
		Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
			return consume(Record{ID: "one", Text: "hello"})
		}),
	})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("worker cancellation error = %v", err)
	}
}

func TestWorkerCancellationHelper(t *testing.T) {
	if os.Getenv("WALDO_WORKER_CANCELLATION_HELPER") != "1" {
		return
	}
	_, _ = io.Copy(io.Discard, os.Stdin)
	time.Sleep(time.Hour)
}

func TestGracefulCancellationLetsLauncherReapWorker(t *testing.T) {
	directory := t.TempDir()
	launcher := filepath.Join(directory, "launcher")
	pidPath := filepath.Join(directory, "worker.pid")
	markerPath := filepath.Join(directory, "stopped")
	script := `#!/bin/sh
sleep 30 &
worker=$!
trap 'kill "$worker" 2>/dev/null; wait "$worker" 2>/dev/null; printf stopped > "$2"; exit 0' TERM
printf '%s' "$worker" > "$1"
wait "$worker"
`
	if err := os.WriteFile(launcher, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	command := exec.CommandContext(ctx, launcher, pidPath, markerPath)
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	configureGracefulCancellation(command)
	if err := command.Start(); err != nil {
		t.Fatal(err)
	}
	var workerPID int
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		contents, err := os.ReadFile(pidPath)
		if err == nil {
			if _, err := fmt.Sscanf(string(contents), "%d", &workerPID); err == nil {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if workerPID == 0 {
		cancel()
		_ = command.Wait()
		t.Fatal("launcher did not record its worker PID")
	}
	cancel()
	_ = command.Wait()
	if _, err := os.Stat(markerPath); err != nil {
		t.Fatalf("launcher did not handle SIGTERM: %v", err)
	}
	if err := syscall.Kill(workerPID, 0); !errors.Is(err, syscall.ESRCH) {
		t.Fatalf("launcher worker %d remains after cancellation: %v", workerPID, err)
	}
}

func TestGracefulCancellationForcesUnresponsiveLauncherDown(t *testing.T) {
	previous := workerExitDrain
	workerExitDrain = 100 * time.Millisecond
	defer func() { workerExitDrain = previous }()
	directory := t.TempDir()
	launcher := filepath.Join(directory, "launcher")
	ready := filepath.Join(directory, "ready")
	if err := os.WriteFile(launcher, []byte("#!/bin/sh\ntrap '' TERM\nprintf ready > \"$1\"\nsleep 30\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	command := exec.CommandContext(ctx, launcher, ready)
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	configureGracefulCancellation(command)
	if err := command.Start(); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(ready); err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, err := os.Stat(ready); err != nil {
		cancel()
		_ = command.Wait()
		t.Fatalf("launcher did not become ready: %v", err)
	}
	started := time.Now()
	cancel()
	_ = command.Wait()
	if elapsed := time.Since(started); elapsed > 2*time.Second {
		t.Fatalf("unresponsive launcher cancellation took %v", elapsed)
	}
}

func TestWorkerErrorGracefullyStopsLauncherRanks(t *testing.T) {
	directory := t.TempDir()
	launcher := filepath.Join(directory, "launcher")
	pidPath := filepath.Join(directory, "rank.pid")
	markerPath := filepath.Join(directory, "stopped")
	script := `#!/bin/sh
sleep 30 &
rank=$!
printf '%s' "$rank" > "$1"
trap 'kill "$rank" 2>/dev/null; wait "$rank" 2>/dev/null; printf stopped > "$2"; exit 0' TERM
printf '%s\n' '{"kind":"error","schema":1,"error":"synthetic backend failure"}'
wait "$rank"
`
	if err := os.WriteFile(launcher, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	command := exec.CommandContext(context.Background(), launcher, pidPath, markerPath)
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	configureGracefulCancellation(command)
	_, err := runWorkerCommand(context.Background(), "test", command, Request{
		ArtifactDirectory: directory,
		Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
			return consume(Record{ID: "one", Text: "hello"})
		}),
	})
	if err == nil || !strings.Contains(err.Error(), "synthetic backend failure") {
		t.Fatalf("worker error = %v", err)
	}
	if _, err := os.Stat(markerPath); err != nil {
		t.Fatalf("launcher did not reap its rank after backend failure: %v", err)
	}
	contents, err := os.ReadFile(pidPath)
	if err != nil {
		t.Fatal(err)
	}
	var rankPID int
	if _, err := fmt.Sscanf(string(contents), "%d", &rankPID); err != nil {
		t.Fatal(err)
	}
	if err := syscall.Kill(rankPID, 0); !errors.Is(err, syscall.ESRCH) {
		t.Fatalf("launcher rank %d remains after backend failure: %v", rankPID, err)
	}
}

func TestWorkerReportsRecordProducerFailureBeforeGenericEOF(t *testing.T) {
	command := exec.Command("/bin/sh", "-c", `cat >/dev/null; printf '%s\n' '{"kind":"error","schema":1,"error":"worker input ended without begin/end framing"}'`)
	_, err := runWorkerCommand(context.Background(), "test", command, Request{
		ArtifactDirectory: t.TempDir(),
		Records: recordSourceFunc(func(context.Context, func(Record) error) error {
			return errors.New("prepared stream produced 10 of 20 required sequences")
		}),
	})
	if err == nil || !strings.Contains(err.Error(), "prepared stream produced 10 of 20 required sequences") {
		t.Fatalf("worker error = %v", err)
	}
}

func TestWorkerTargetStopsUpstreamRecordStream(t *testing.T) {
	command := exec.Command(os.Args[0], "-test.run=TestWorkerTargetHelper")
	command.Env = append(os.Environ(), "WALDO_WORKER_TARGET_HELPER=1")
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	reported := make(chan struct{})
	streamed := 0
	observation, err := runWorkerCommand(context.Background(), "test", command, Request{
		RunID: "run", Stage: "pretrain", Objective: "causal-language-modeling",
		Parameters: parameters, ArtifactDirectory: t.TempDir(),
		Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
			if err := consume(Record{ID: "first", Text: "hello"}); err != nil {
				return err
			}
			streamed++
			<-reported
			for position := 1; position < 100; position++ {
				if err := consume(Record{ID: fmt.Sprintf("record-%d", position), Text: "unused"}); err != nil {
					return err
				}
				streamed++
			}
			return nil
		}),
		Report: func(event Event) {
			if event.Step == 1 {
				close(reported)
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if observation.Steps != 1 || streamed != 1 {
		t.Fatalf("observation steps/streamed records = %d/%d, want 1/1", observation.Steps, streamed)
	}
}

func TestWorkerTargetHelper(t *testing.T) {
	if os.Getenv("WALDO_WORKER_TARGET_HELPER") != "1" {
		return
	}
	scanner := bufio.NewScanner(os.Stdin)
	reported := false
	for scanner.Scan() {
		var frame WorkerInputFrame
		if err := json.Unmarshal(scanner.Bytes(), &frame); err != nil {
			os.Exit(2)
		}
		if frame.Kind == "record" && !reported {
			reported = true
			fmt.Println(`{"kind":"event","schema":1,"event":{"kind":"progress","message":"target reached","step":1,"tokens":8}}`)
		}
		if frame.Kind == "end" {
			fmt.Println(`{"kind":"complete","schema":1,"observation":{"simulated":false,"steps":1,"consumed_tokens":8,"artifacts":[]}}`)
			os.Exit(0)
		}
	}
	os.Exit(3)
}

func TestWorkerCommandFailsWhenOrphanHoldsOutputStream(t *testing.T) {
	previous := workerExitDrain
	workerExitDrain = 300 * time.Millisecond
	defer func() { workerExitDrain = previous }()
	worker := filepath.Join(t.TempDir(), "fake-python")
	script := `#!/bin/sh
sleep 30 &
while IFS= read -r line; do :; done
exit 0
`
	if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	command := exec.Command(worker)
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	done := make(chan error, 1)
	go func() {
		_, runErr := runWorkerCommand(context.Background(), "TorchTitan", command, Request{
			ArtifactDirectory: t.TempDir(), ArtifactPrefix: "artifacts", Parameters: parameters,
			Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
				return consume(Record{ID: "one", Text: "hello"})
			}),
		})
		done <- runErr
	}()
	select {
	case runErr := <-done:
		if runErr == nil || !strings.Contains(runErr.Error(), "held its output stream open") {
			t.Fatalf("orphan error = %v", runErr)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("runWorkerCommand hung after the worker exited with an orphan holding stdout")
	}
}

func TestWorkerCommandFailsWhenOrphanHoldsPipesAndWorkerNeverReadsInput(t *testing.T) {
	previous := workerExitDrain
	workerExitDrain = 300 * time.Millisecond
	defer func() { workerExitDrain = previous }()
	worker := filepath.Join(t.TempDir(), "fake-python")
	script := `#!/bin/sh
sleep 30 &
exit 0
`
	if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	parameters, err := ResolveParameters(Parameters{Steps: 100, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	command := exec.Command(worker)
	command.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	done := make(chan error, 1)
	go func() {
		_, runErr := runWorkerCommand(context.Background(), "TorchTitan", command, Request{
			ArtifactDirectory: t.TempDir(), ArtifactPrefix: "artifacts", Parameters: parameters,
			Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
				for index := 0; index < 20000; index++ {
					if err := consume(Record{ID: fmt.Sprintf("record-%d", index), Text: strings.Repeat("harbor lanterns ", 8)}); err != nil {
						return err
					}
				}
				return nil
			}),
		})
		done <- runErr
	}()
	select {
	case runErr := <-done:
		if runErr == nil {
			t.Fatal("expected a failure when the worker exits without draining input")
		}
	case <-time.After(20 * time.Second):
		t.Fatal("runWorkerCommand hung writing records to a worker that exited")
	}
}

func TestWorkerCommandToleratesForeignStdoutLines(t *testing.T) {
	worker := filepath.Join(t.TempDir(), "fake-python")
	script := `#!/bin/sh
while IFS= read -r line; do :; done
printf '%s\n' 'NOTE: Redirects are currently not supported in Windows or MacOs.'
printf '%s\n' 'spark-1:42:99 [0] NCCL WARN Connect to 10.10.10.13<45191> failed : Connection refused'
printf '%s\n' '{"kind":"event","schema":1,"event":{"kind":"progress","message":"step 1","step":1,"tokens":2}}'
printf '%s\n' 'W0813 12:00:00.000000 42 torch/distributed/elastic/agent.py:1 some warning'
printf '%s\n' '{"kind":"complete","schema":1,"observation":{"simulated":false,"steps":1,"consumed_tokens":2,"final_loss":1.0,"artifacts":[]}}'
`
	if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	reported := false
	observation, err := runWorkerCommand(context.Background(), "TorchTitan", exec.Command(worker), Request{
		ArtifactDirectory: t.TempDir(), ArtifactPrefix: "artifacts", Parameters: parameters,
		Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
			return consume(Record{ID: "one", Text: "hello"})
		}),
		Report: func(event Event) { reported = true },
	})
	if err != nil {
		t.Fatalf("foreign stdout lines must not fail the run: %v", err)
	}
	if observation.Simulated || observation.Steps != 1 || !reported {
		t.Fatalf("observation = %+v, reported = %v", observation, reported)
	}
}

func TestWorkerCommandKeepsCompletionWhenWorkerExitsImmediately(t *testing.T) {
	worker := filepath.Join(t.TempDir(), "fake-python")
	script := `#!/bin/sh
while IFS= read -r line; do :; done
printf '%s\n' '{"kind":"event","schema":1,"event":{"kind":"progress","message":"step 1","step":1,"tokens":2}}'
printf '%s\n' '{"kind":"complete","schema":1,"observation":{"simulated":false,"steps":1,"consumed_tokens":2,"final_loss":1.0,"artifacts":[]}}'
exit 0
`
	if err := os.WriteFile(worker, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	parameters, err := ResolveParameters(Parameters{Steps: 1, BatchSize: 1, SequenceLength: 8, LearningRate: 0.001, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	for attempt := 0; attempt < 40; attempt++ {
		observation, err := runWorkerCommand(context.Background(), "MLX", exec.Command(worker), Request{
			ArtifactDirectory: t.TempDir(), ArtifactPrefix: "artifacts", Parameters: parameters,
			Records: recordSourceFunc(func(_ context.Context, consume func(Record) error) error {
				return consume(Record{ID: "one", Text: "hello"})
			}),
		})
		if err != nil {
			t.Fatalf("attempt %d: worker that exits right after completing must not fail: %v", attempt, err)
		}
		if observation.Steps != 1 {
			t.Fatalf("attempt %d: observation = %+v", attempt, observation)
		}
	}
}
