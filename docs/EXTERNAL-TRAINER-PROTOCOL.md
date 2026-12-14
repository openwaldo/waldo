# External trainer protocol 1

Single-process external trainers use `waldo-trainer.yaml` (ADR 0092).
The manifest declares schema/protocol 1, a module or script entrypoint,
`commands: {resolve, train, evaluate}`, objectives, launch profiles, an output
profile and named `python-lock` environments. `schemas.architecture` and
`schemas.parameters` name self-contained JSON Schema 2020-12 documents.
WALDO reads them without running application code; remote/file references are
refused. There is no probe command. Tokenizer application execution and
distributed launch are planned separately.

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
for NaN/Inf, checks all file hashes and rejects remote-code hooks. With held-out
evaluation, the selection is the lowest loss (earliest tie), or the final step
when requested. The selected file must be reloaded and evaluated; its loss
must agree with the selected checkpoint within max(0.02, 1%).

`evaluate` receives a begin payload with supplied weights and no resume,
held-out record frames and `end`. It returns one `evaluate` frame with an
`evaluation` payload at step zero and consumed tokens zero. The same NLL/count
checks apply. Evaluation creates no training run.

## Limits and qualification

The CPU stdlib conformance fixture and CLI lifecycle fixture compare resumed
and uninterrupted weight files byte for byte. This is a claim about those
fixtures, not arbitrary frameworks or accelerators. Finite epoch streams pad only the partial final batch with all-masked PAD
sequences and zero consumption, preserving native step rounding. Trainers must
ignore those targets and normalize by actual supervised targets. An entirely
missing step fails before training. Token-budget streams repeat deterministically.
Checks detect faulty trainers, not malicious code running as the operator.
Environment allowlisting and read-only source files do not create a sandbox.
