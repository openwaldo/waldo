# External trainer protocol 1

External trainers use `waldo-trainer.yaml` (ADR 0092).
The manifest declares schema/protocol 1, a module or script entrypoint,
`commands: {resolve, train, evaluate}`, objectives, launch profiles, an output
profile and named `python-lock` environments. `schemas.architecture` and
`schemas.parameters` name self-contained JSON Schema 2020-12 documents.
WALDO reads them without running application code; remote/file references are
refused. There is no probe command. Tokenizer applications use the codec below.

Every stdout line is one JSON object with `kind` and `protocol: 1`. Diagnostics
belong on stderr. Unknown fields, missing required values, extra responses and
frames larger than 16 MiB are errors. An error response carries `kind: error`,
`error` and `error_class`.

## Resolution

`resolve` receives architecture, `parameters.external_trainer_parameters`,
WALDO-owned `data` and `world`. It returns the complete trainer parameter map
at the same nested path, `batch: {micro_batch_sequences, accumulation_steps,
world_size}` and `runtime: {frameworks, devices, driver, cuda}`. Each device has
`name`, `kind` and `memory_bytes`; use `unavailable` for absent driver/CUDA.
The batch product must equal native `batch_size`. WALDO performs a second
single-process resolve and requires the same trainer parameter hash.
All trainer parameters enter portable identity; batch decomposition and runtime
observations enter only run evidence. Static schema bytes enter the plan and
are checked again during offline inspection.

## Training and evaluation

`train` receives `begin`, followed by `evaluation_record` and packed `record`
frames, then `end`. The begin payload supplies immutable architecture and
parameter hashes, tokenizer facts, data policy, held-out pins, initialization,
resume state and output paths. `parameters.external_trainer_parameters` contains
trainer settings. Data policy uses native `batch_size`, seeds, cadence and
`artifact_selection`; it never receives optimizer defaults from WALDO.
Records contain token IDs, target loss masks, ordinal and corpus consumption.
Trainers never receive the index or Parquet inputs.

Output is `event` frames followed by one `complete`. Events carry log, progress,
checkpoint or evaluation payloads. Evaluations report step, consumed tokens,
NLL sum, target count, text bytes, loss and bits per byte. WALDO checks exact
held-out counts, finite values and the NLL-derived metrics. Consumption must
match the WALDO-owned stream, and counters must be monotonic.

Each checkpoint declares files with path, size, SHA-256, role and format.
WALDO verifies and copies them into a durable bundle, writes its own manifest,
and persists its hash before reporting checkpoint progress. The private
consumption ledger and durable bundles live outside trainer HOME. Resuming
retains the run ID and BOM, verifies the entire bundle and execution boundary,
and emits only sequences after the checkpoint. Pickle belongs only in private,
hash-verified checkpoints; a PyTorch trainer must use `weights_only=True`.

Completion names exactly one `model.safetensors` and optionally JSON
configuration/tokenizer assets. WALDO parses headers, scans floating tensors
for NaN/Inf, checks all file hashes and rejects remote-code hooks and kernel
selectors (the [published JSON key list](MODEL-EXPORTS.md#external-trainer-models)),
including `quantization_config`; published weights are unquantized. With held-out
evaluation, the selection is the lowest loss (earliest tie), or the final step
when requested. The selected file must be reloaded and evaluated; its loss
must agree with the selected checkpoint within max(0.02, 1%).

For `output: huggingface`, completion requires published `config.json` with a
non-empty string `model_type` and `tokenizer.json`, in addition to the weights.
Missing files, invalid `model_type` and remote-code hooks fail with
`artifact-integrity`. Go does not check a list of Transformers architectures;
actual loading is proven only by the reference trainer E2E. The `safetensors`
profile retains its existing checks and makes no loader promise.

`evaluate` receives a begin payload with supplied weights and no resume,
held-out record frames and `end`. It returns one `evaluate` frame with an
`evaluation` payload at step zero and consumed tokens zero. The same NLL/count
checks apply. Evaluation creates no training run.

## Distributed launch

`distributed` uses torchrun with a pinned interpreter and isolation flags for
both launcher and ranks. `--launch-profile distributed --processes-per-node 2`
selects two local ranks; hostfile/Fuzzball orchestration discovers homogeneous
host topology and reuses the native stage acknowledgements and verified staging.
Manual shared-plan multi-node external launches are refused. Evaluate-only
uses one process and never joins a training rendezvous.

Each node's local rank zero receives its node-local stream. A record belongs
to rank `ordinal % world_size`. After each global micro-batch, WALDO sends
`micro_batch_end` with the next global ordinal, including on nodes with padding.
The trainer distributes local records to ranks, performs collectives and reports
global consumption. Only global rank zero may emit result frames and publish
artifacts. Each coordinator checks the same full consumption ledger.

Source, environment, resolved data/parameter and checkpoint pins are verified
before a secondary acknowledges readiness. Readiness runs environment code
with the same explicit environment and verified source cwd as training.
Native and external launchers share the HCA/DMA-BUF/GDR/channel policy (ADR 0094).
The native observed-transport report depends on worker-side barriers, per-rank
log parsing and collectives; arbitrary external trainers do not execute that
worker. External launch records therefore describe requested policy, not
confirmed transport. Shared external diagnostic reporting remains a follow-up.

## Limits and qualification

The CPU stdlib conformance fixture and CLI lifecycle fixture compare resumed
and uninterrupted weight files byte for byte. This is a claim about those
fixtures, not arbitrary frameworks or accelerators. The opt-in two-RTX-3090
CUDA FP64 autograd/NCCL fixture also compares resumed and uninterrupted weights
byte for byte with PyTorch 2.10.0 and Python 3.12.16. Finite epoch streams pad only the partial final batch with all-masked PAD
sequences and zero consumption, preserving native step rounding. Trainers must
ignore those targets and normalize by actual supervised targets. An entirely
missing step fails before training. Token-budget streams repeat deterministically.
The Qwen3 reference also passed byte-identical committed-step resume through the
real CLI on ARM64 CPU, one GB10, and two RTX 3090 GPUs on one AMD64 host:
Python 3.12.3, PyTorch 2.10.0 (CPU/cu128), Transformers 5.3.0, FP32 eager
attention, dropout 0.1, global batch four, sequence length 16 and twelve steps.
These claims apply to that tiny fixture at unchanged topology and runtime.
See [Testing](TESTING.md#qwen3-reference-protocol-tests) for the harness.

Checks detect faulty trainers, not malicious code running as the operator.
Environment allowlisting and read-only source files do not create a sandbox.

## Optional tokenizer application

A top-level compose `tokenizer` selects a pinned source and `configuration`
validated against `schemas.configuration`. Its `waldo-tokenizer.yaml` declares:

```yaml
kind: waldo-tokenizer
schema: 1
name: example
protocol: 1
entrypoint: {module: codec}
commands: {serve: serve}
schemas: {configuration: configuration.json}
tokenizer:
  name: example-byte
  vocabulary_size: 259
  special_tokens: {pad: 0, bos: 1, eos: 2}
  deterministic: true
```

Static vocabulary and special-token facts come from this manifest, never a
probe. `environments` may be omitted: by default the app uses the verified
trainer environment. A compose `tokenizer.environment` instead selects a named
lock from the tokenizer manifest. Both use the same restricted launch policy.

WALDO starts one `serve` process per compose/evaluation session. Each request
and response is a JSON object with matching `kind`, `protocol: 1` and increasing
integer `id` (starting at 1). The first request has kind `serve` and
`configuration`; its response has `runtime`, a nonempty map of runtime component
names to versions. Subsequent `encode` requests carry `text` and return `tokens`
(an array, including an empty array for empty input). `decode` requests carry
`tokens` and return `text`. Omitted text/tokens in requests mean empty values.
Encoding adds no BOS/EOS or padding: WALDO owns those and conversation masks.
Counting uses encode, ensuring identical token counts and IDs. An `error` frame
carries `error_class` and `error`. Unknown fields, invalid IDs, wrong kinds,
out-of-vocabulary tokens and frames over 16 MiB fail the operation. Errors are
sticky and propagate through both planning counts and streaming tokenization.
WALDO terminates and reaps the session process on completion or cancellation.

The plan pins source, configuration, its schema document/hash, static tokenizer
facts and any separately selected environment. An inherited environment is
already pinned as the trainer environment. Launch and handshake runtime facts
enter only the run evidence. Checkpoint identity covers the complete tokenizer
pin. Without the application block, byte and embedded trained byte-BPE codecs
continue through the native path. Tests use a tiny stdlib byte codec and verify
app resume against uninterrupted training; no large tokenizer assets are
committed. Applications using downloaded assets must pin their SHA-256 values
in configuration and verify them before completing the handshake.
