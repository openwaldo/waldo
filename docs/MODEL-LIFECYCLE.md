# Model lifecycle

The model lifecycle separates a stable architecture from an append-only history
of explicit training runs. On Apple Silicon, WALDO automatically discovers a
Metal-capable Python installation of MLX and performs real decoder training.
It never silently substitutes simulation for training.

All durable formats in this document use schema 1.

## Machine configuration

Logical corpus paths use one configured index checkout. Model state and the
verified shard cache have independent locations:

```bash
waldo config set index /path/to/waldo-index
waldo config set model.root /fast-disk/waldo-models
waldo config set lookaside.cache /fast-disk/waldo-cache
```

Defaults are `~/.waldo/models` and a user-scoped lookaside cache beneath the
operating system's temporary directory. Verified objects remain available
while an operation is active and across a failure or interruption. After a
successful operation commits, WALDO removes every cache object that operation
used by default. Repeated experiments over the same large corpus can opt into
reuse and set a sufficient LRU bound:

```bash
waldo config set lookaside.cache.retain-completed true
waldo config set lookaside.cache.max-size 30GiB
```

With retention disabled, `lookaside.cache.max-size` bounds recovery objects
left by incomplete operations. With retention enabled, it also bounds objects
kept after successful commands. Set it above the complete reusable working set;
the cache may temporarily exceed the bound while an operation is active.
Multi-stage composes materialize only the stage about to run. A successful
stage releases its objects before the next stage is materialized; a failed or
interrupted stage retains its verified objects for retry. Operators can inspect
or reclaim this storage with `waldo lookaside cache status` and
`waldo lookaside cache clean`; cleanup protects running and resumable runs
unless `--all` is explicitly selected.
`model.backend` defaults to `auto`. On macOS it selects MLX and requires Apple
Silicon. On Linux it probes Python environments in deterministic order,
preferring an installed TorchTitan and then an installed PyTorch. It never
falls back to simulation. `mlx`, `torchtitan`, and `pytorch` are explicit
machine-local overrides; `fake` is an explicit simulation mode for development
and automated lifecycle tests whose artifacts are permanently marked as
simulated.

Backend resolution happens before corpus materialization or a run record is
created. A missing or unusable selected backend therefore fails immediately
with platform-appropriate official
installation guidance. On Linux, WALDO reports the detected distribution,
Python candidates, and NVIDIA/AMD tooling. It gives the matching
package-manager command for Python prerequisites and directs the operator to
the official CUDA, ROCm, or CPU PyTorch selector; it does not assume a distro
package named `pytorch` is correct. MLX and single-process PyTorch are
executable adapters. PyTorch verifies a real operation on its selected Linux
CPU, NVIDIA CUDA, or AMD ROCm device before a run is created. TorchTitan
verifies its current package APIs and every visible GPU, launches one rank per
GPU on a single Linux node, and records the complete device set.

## Basic commands

```bash
waldo model init small --preset 10m
waldo model list 'small*'
waldo model summary small
waldo model train small core/books science/papers
waldo model bom small
waldo model export small ./small-export
waldo model chat small
waldo model rm small
```

## Downloaded open-weight origins

`model pull` is the explicit command for importing a supported external model
into WALDO's managed model store. Schema 1 acquires training-quality Hugging
Face Safetensors, resolves
the requested reference to an immutable repository commit, hashes every source
artifact, validates the architecture, tokenizer, tensor names, shapes, and
precision, and streams the tensor bytes into WALDO's canonical names:

```bash
waldo model pull llama-base huggingface://organization/model@main
waldo model train llama-base core/books --epochs 1
```

Private or gated repositories use `HF_TOKEN` or the standard Hugging Face token
file. Source downloads live only in private staging and are removed after the
managed artifact has been verified. `ORIGIN-BOM.json` retains the repository,
requested reference, resolved commit, license when declared, and hashes of all
acquired files; it does not retain a redundant copy of the source weights.
A WALDO release's origin also keeps its lineage and training evidence
([ADR 0084](adr/0084-record-model-lineage.md), [ADR 0089](adr/0089-publish-training-provenance-across-lineage.md)). Origins can
also come from a join run's exported package (provider `waldo-join`; [ADR 0087](adr/0087-import-exported-packages-from-a-directory.md)) or a merge (provider
`merge`, under `<model.root>/.merges`; [ADR 0085](adr/0085-merge-models-with-a-common-ancestor.md)).
`MODEL-BOM.json` selects the origin until a complete real training run produces
new current weights.

Schema 1 initially accepts standard bias-free Llama weights with
`OpenWALDOTokenizer`, vocabulary size 259, and F32, F16, or BF16 tensors. Pull
also accepts the legacy `OpenWALDOByteTokenizer` class name used by older WALDO
exports; both names identify the same byte tokenizer. That is the format
produced by WALDO's Hugging Face export, which also carries a trained
`waldo/byte-bpe` tokenizer as `openwaldo_tokenizer.json`; pull restores it into
the architecture when its vocabulary size matches `config.json`. Other
tokenizers or architectural variants fail before publication rather than being numerically converted or
silently retokenized.

A compose can use this same verified importer without first creating a visible
base model:

```yaml
base:
  source: huggingface://organization/model@0123456789abcdef0123456789abcdef01234567
```

Direct compose sources must name an immutable commit. WALDO inherits the
verified architecture when `architecture` is omitted, or treats a supplied
architecture as an exact assertion. Acquired origins are content-addressed
beneath `<model.root>/.origins`, hidden from `model list`, and reused by later
composes. Target models hard-link cached artifacts when the filesystem permits
and copy them otherwise. The resulting model retains the same `ORIGIN-BOM.json`
provenance as an explicit `model pull`. Merged origins (`base.merge`) live
beneath `<model.root>/.merges`; `model rm` removes a model, not the cached
origin or merge it was built from. Unlike a pinned source, a merge cannot be
fetched again: a merge-based model is composed again or extended only while
its `.merges` entry is there.

`init` creates an untrained immutable architecture. `train` resolves one or
more recursive index selections, deduplicates them into an OpenWALDO BOM,
materializes size- and SHA-256-verified Parquet through the shared cache, and
appends one run. `--audit` additionally verifies shard structure, embedded
attestations, and declared totals; legacy or unattested shards then receive the
normal deep record scan. Before training, WALDO deterministically
holds out one percent of records, capped at 256 records and 1 MiB of text, and
pins that exact selection in the run BOM. Held-out records never enter a
training epoch. A one-record corpus records no holdout because a real split is
impossible. The current compact default is one pass,
batch size 8, the architecture context length, learning rate 0.0003, and seed
42. `--epochs <n>` controls complete passes over the selected records and
defaults to 1. For the built-in byte tokenizer, WALDO counts exact packed
byte-token targets for all epochs rather than reusing the manifest's reference
token estimate. It then reports and persists the derived optimizer-step count:

```text
steps = ceil(byte targets / (batch size × sequence length))
```

The byte-target count excludes the held-out set. Backends evaluate its
per-record EOS-packed sequences without gradients and report `heldout_loss`
and `heldout_perplexity`; the old current-training-batch loss is not presented
as evaluation.

Compose-driven models may instead pin either
`tiktoken/r50k_base@tiktoken-r50k-base` with vocabulary size 50259 or
`tiktoken/cl100k_base@tiktoken-cl100k-base` with vocabulary size 100259. WALDO
encodes canonical text in Go from bundled offline vocabularies and streams
identical token IDs to MLX or PyTorch. For `r50k_base`, pad, BOS, and EOS use
IDs 50256 through 50258; for `cl100k_base`, they use IDs 100256 through 100258.
Chat uses the persisted tokenizer identity and the same codec for prompts and
generated IDs.

Real backends commit checkpoint directories containing model weights,
optimizer state, runtime random state, and state metadata before reporting the
checkpoint to WALDO. Repeating the exact `model train` command after Ctrl-C
resumes the same run ID and immutable run BOM. WALDO verifies every checkpoint
member, restores the pinned backend revision, positions the deterministic input
stream at the saved step, and continues. For the multi-node node-local data
plane, WALDO builds a compact, Run-BOM-bound prepared stream concurrently with
the first GPU attempt. Its manifest indexes global ordinal ranges, allowing
resume to skip chunks before `checkpoint step × global batch size` and verify
only the suffix that will be consumed. Legacy or unavailable caches retain the
deterministic prefix-replay fallback. `RUN.json`
records each attempt. A changed corpus, epoch count, profile, backend, or
execution environment is a new run rather than an unsafe resume.

A compose's `checkpoint_every` saves by steps. On MLX,
`waldo config set training.checkpoint-minutes 30` also saves once 30 minutes of
wall clock have passed since the last save, so a slow run still stops cheaply.
The running worker rereads the setting at most every 30 seconds, counts a
resume's minutes from its start, and saves only at the end of an optimizer step;
a compose with `checkpoint_every: 0` gets no clock-saved checkpoints. Clock-saved
checkpoints resume like any other but are not artifact-selection candidates
unless held-out scoring lands on the same step.

PyTorch and TorchTitan resumable checkpoints keep FP32 master weights even
when the architecture declares a reduced portable `parameter_dtype`. This
preserves exact optimizer continuation. WALDO converts only the selected
terminal artifact, then verifies that representation against the held-out set.

When a held-out set exists, WALDO evaluates step 1, every configured periodic
boundary, and the terminal step. Compiled PyTorch/TorchTitan runs add early
safety boundaries at steps 100 and 1000 when those steps exist.
`evaluate_every: 0` disables periodic evaluation but never the terminal
artifact-quality gate. PyTorch and TorchTitan compare compiled
compute-precision execution, eager compute-precision execution, eager FP32
master weights, and the reloaded publishable artifact under the same FP32
semantics used by chat inference. They fail immediately on material drift at
any boundary. Training also stops before an optimizer update when loss or the
optimizer-step gradient norm is non-finite. WALDO publishes the
persisted candidate with the lowest finite publishable `heldout_loss`, not
necessarily the last optimizer step. It reloads the selected terminal artifact
and evaluates that saved file again before completion. `RUN.json` records the
selected step, token count, metric, and value. Summaries distinguish the last
optimizer-step metric from the selected and reloaded artifact metrics. The
full requested training budget still runs when validation passes; this
selection rule is not early stopping. A stage that declares
`artifact_selection: final` publishes its last optimizer step instead, for
runs whose last weights are what matters, such as a fine-tune that will be
continued or a run whose weights are combined with others afterwards; that
artifact is reloaded and verified against its held-out loss the same way.

`waldo model train <name> <compose-file> --evaluate-only` scores the model's
current weights on the held-out records the compose's first stage selects,
through the selected backend's worker, and prints the held-out loss, the
held-out set's size and SHA-256, and the weights' SHA-256. It trains nothing,
writes no weights, records no run, and runs on this host on MLX or PyTorch, not
TorchTitan or simulated backends; the training-parameter, `--hostfile`,
multi-node, and `--audit` flags are refused. The compose must declare the
model's architecture or inherit it; `initialization` and `dropout` are not
compared, nor is the tokenizer when the compose trains one. Only its first
stage's corpora need to be available.
Held-out selection depends on the corpus, filters, objective, evaluation
parameters, and seed, not on the training budget, so different models scored
with the same compose see the same records; with a training stage's own seed
they see exactly the records that training held out. The result compares
weights; it does not promote a model.

PyTorch/TorchTitan training, artifact verification, and chat inference execute
one embedded model implementation owned by `internal/pytorchruntime`. Runtime
configuration must match the immutable model architecture before chat starts.
This prevents shape-preserving features such as QK normalization from silently
differing between training and inference.

Standard Llama-based Hugging Face, MLX-LM, GGUF, and Ollama exports fail closed
when the WALDO architecture enables parameter-free QK normalization. Those
runtimes cannot currently preserve its attention math. Native WALDO artifacts
remain usable; portable export requires an exact runtime implementation first.

Compatibility repairs change WALDO-derived token-source mechanics rather than
user intent. An older fixed-token run with a verified checkpoint may increase
an insufficient deterministic pass limit (`fixed-token-capacity-v1`) or upgrade
to the on-demand repeating stream (`streaming-token-source-v1`). The immutable
run BOM remains unchanged and the new `RUN.json` attempt records the complete
effective parameters. Corpus identity, held-out split, target steps, optimizer,
schedule, backend, topology, and every other parameter must still match.

Epoch boundaries remain part of one continuous-EOS token stream, while each
epoch gets a deterministic seed-derived shuffle. Exact low-level or multi-stage
parameters belong in a model compose.

`model bom` writes JSON to standard output unless an output file is supplied.
`model export` requires a new destination directory because a model contains
multiple artifacts and provenance records. Its default `waldo` package exposes
the portable aggregate as `BOM.json` and always adds `EU-BOM.json`; the managed
model retains the internal `MODEL-BOM.json` name. Configure the provider once
with `waldo config set disclosure.provider provider.json`. A normal export
fails before publication if required disclosure facts are absent, while
`--allow-incomplete` writes a conspicuously marked development draft. When
`signing.method` is configured, export automatically signs both BOMs and fails
if signing fails. Otherwise it succeeds with an unsigned warning. `model rm`
accepts only exact model names.

The complete package layouts, BOM layers, conversion rules, signing behavior,
failure modes, and consumer examples are in
[the model export guide](MODEL-EXPORTS.md).

`--format huggingface` exports the current verified origin or complete,
non-simulated run as a standalone Transformers package. WALDO rewrites only the Safetensors
header: tensor bytes remain unchanged while names move to the standard Llama
layout and container metadata identifies PyTorch. The package includes
`architecture.py`, the tokenizer implementation and configuration (the
schema-1 byte tokenizer, or a trained `waldo/byte-bpe` tokenizer with its
`openwaldo_tokenizer.json` artifact), `BOM.json`, and `EU-BOM.json`. The tokenizer is custom code, so
Transformers callers load it with `trust_remote_code=True`; the model itself
uses the standard Llama configuration. A model without a usable origin or real
run is rejected rather than exporting simulated or incomplete artifacts.

`--format mlx` emits the same standard Llama tensor names with Safetensors
metadata for MLX, an executable binding to MLX-LM's Llama model, and the same
explicit tokenizer. It is a separate package, not a second copy bundled
into the Hugging Face export. Tensor data is again copied byte-for-byte; only
the container header and surrounding runtime files differ.

`--format gguf` streams the current weights into one GGUF v3 `model.gguf` for
llama.cpp-compatible runtimes such as LM Studio. It preserves BF16 or F16
matrix precision, promotes one-dimensional normalization weights to F32,
applies the Llama Q/K head layout required by GGUF, and embeds WALDO's byte
tokenizer. `--format ollama` produces the same GGUF representation plus a
portable `Modelfile` referencing `./model.gguf` and the architecture context
length. Both packages contain `BOM.json` and `EU-BOM.json`; they do not include
a redundant Safetensors copy.

```bash
waldo model export small ./small-gguf --format gguf
waldo model export small ./small-ollama --format ollama
ollama create small -f ./small-ollama/Modelfile
```

All derived exports preserve the model's immutable interaction contract
automatically. Raw models remain raw; conversational models receive their
pinned template; models declaring `interaction.tools: true` also receive tool
schema, call, argument, and result handling. Hugging Face and MLX use tokenizer
chat-template metadata, GGUF embeds `tokenizer.chat_template`, and Ollama emits
the equivalent `Modelfile` template. No format-specific tool flag is required.

`model chat` opens the BOM-selected current origin or newest complete
real-weight run, verifies its weights, configuration, and tokenizer, and uses
the compatible runtime for an origin or the backend recorded by a run. MLX
sessions use incremental key/value caching; PyTorch and TorchTitan-produced
weights use a single-process PyTorch session on the selected Linux device:

```bash
waldo model chat small
waldo model chat small "Once upon a time"
printf 'Once upon a time' | waldo model chat small
waldo --json model chat small "Once" --max-tokens 64 --temperature 0 --seed 7
printf '"Once"\n"Linux is"\n' | waldo --json model chat small --prompts --temperature 0
waldo model chat conversation --run-id <completed-run-id> --raw --temperature 0 "Linux is"
waldo model chat conversation --run-id <interrupted-run-id> --checkpoint-step 12000 --raw "Linux is"
```

No generation option is required. Defaults are 256 maximum tokens,
temperature 0.8, and top-p 0.95. A zero temperature is deterministic; `seed`
makes sampling reproducible. Interactive sessions support `/clear`, `/help`,
and `/exit`. On a terminal, WALDO periodically re-renders the accumulated
response so Markdown appears while generation is still running. Control and
invalid UTF-8 bytes are escaped so model output cannot emit terminal control
sequences. Redirected output is rendered once without cursor controls. JSON is
one-shot and includes model and run identity, prompt, text, token count, finish
reason, and generation duration.
With `--prompts`, `--json` chat instead reads one JSON string prompt per
standard-input line and writes one compact JSON result per line, so many
prompts share a single model open and verification.

`--run-id` selects the verified published artifact from a specific completed
real run instead of the model's current run. This supports stage-by-stage
regression diagnosis without changing model state. Pairing `--run-id` with an
exact `--checkpoint-step` instead selects a durable checkpoint from an
interrupted real run. WALDO verifies every checkpoint artifact's recorded size
and SHA-256, binds `state.json` to the run, architecture, backend revision,
step, and token position, and validates the weights and tokenizer against the
immutable architecture before inference. New state records also bind the model
ID directly; historical schema-1 states without `model_id` inherit that binding
from their hash-verified Run BOM. A recorded model ID must match exactly. WALDO
never guesses the latest checkpoint, marks the run complete, or changes
`current_run_id`. JSON output identifies the run, checkpoint step, and
interrupted-checkpoint source.
`--raw` bypasses the model
interaction template and performs causal continuation, which is useful when
testing a pretraining artifact before conversation tuning.

The built-in byte-tokenizer models are causal pretraining models and carry no
chat template. Interactive mode therefore performs raw continuation;
instruction-following behavior requires later supervised fine-tuning and a
pinned chat template. Generation is ephemeral and does not mutate lifecycle
state or claim a new BOM observation.

The MLX, PyTorch, and TorchTitan adapters support `decoder-transformer`
architectures pinned to the byte, `r50k_base`, or `cl100k_base` tokenizer
contracts described above. Unsupported tokenizer identities, revisions, or
vocabulary sizes fail during backend resolution before a run record is
created. WALDO records the selected Python path, framework version, host,
device, accelerator identity, and accelerator memory when applicable in the
run BOM.

## Model compose

A model compose is strict YAML or JSON. The command supplies the local model
name, so the portable file contains no name and can be reused. The
[model compose guide](MODEL-COMPOSE.md) is the authoritative field reference;
this section describes its place in the model lifecycle:

```yaml
kind: waldo-model-compose
schema: 1

# Optional. Omit this block to initialize a blank architecture. Use exactly one
# of model, source, or merge (see MODEL-COMPOSE.md).
base:
  model: llama-base
  # Optional assertion; WALDO always pins the resolved value into PLAN.json.
  origin_sha256: <origin-bom-sha256>

architecture:
  family: decoder-transformer
  context_tokens: 2048
  vocabulary_size: 259
  hidden_size: 384
  intermediate_size: 1024
  layers: 6
  attention_heads: 6
  key_value_heads: 2
  tie_embeddings: true
  parameter_dtype: bfloat16
  tokenizer:
    name: byte
    revision: builtin-byte-schema-1

stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora:
      - core/books
      - core/common-pile/foodista
    parameters:
      profile: causal-pretrain-shuffled
      tokens: 20480000
      batch_size: 2
      sequence_length: 1024
      learning_rate: 0.0003
      seed: 7

      # Optional overrides; omitted values resolve from the profile.
      weight_decay: 0.1
      warmup_steps: 100
      checkpoint_every: 500
      evaluate_every: 500
      evaluation_fraction: 0.01
      evaluation_max_records: 256
      evaluation_max_bytes: 1048576
      shuffle_buffer_records: 1024
      shuffle_buffer_bytes: 67108864
```

Use `architecture.dropout` for recorded residual dropout. Multi-corpus runs
that need unequal exposure use `profile: causal-pretrain-weighted` and declare an
integer weight for every resolved corpus path:

```yaml
architecture:
  dropout: 0.1
stages:
  - name: pretrain
    corpora:
      - path: core/books/gutenberg
        weight: 1
      - path: core/common-pile/wikimedia
        weight: 2
    parameters:
      profile: causal-pretrain-weighted
```

Weights define relative tokenizer-target exposure, not sampling probabilities
or duplicated source records. They are preserved in the run BOM and exact
consumption remains backend-validated. Built-in MLX and PyTorch workers apply
dropout to attention and feed-forward residual branches during training and
disable it during evaluation and inference.

Scalar corpus paths and the older `parameters.corpus_weights` map remain
accepted. A configured corpus entry can also carry license, language, source,
and date filters; stage-wide and corpus-local filters are combined and pinned
in the corpus BOM before held-out selection and training. Exact scanning
policies record training-eligible row counts by corpus and can warn before
training when a selected corpus has no rows. Indexed policies avoid that scan;
actual positive per-corpus token consumption provides the final evidence.
Corpora with zero consumption remain selected in the BOM but are omitted from
the positive observed-consumption list; WALDO still requires that the listed
per-corpus token targets sum exactly to total consumption.

Run it with:

```bash
waldo model train example model.yaml
```

Unknown fields, additional YAML documents, incomplete architecture, unsupported
objectives, empty or duplicate corpus selections, incomplete weighted corpus
maps, duplicate stage names, and invalid parameters are rejected. Corpus values
are index paths, never raw directories or corpus exports. Explicit paths
discover their checkout; logical paths use the current or configured checkout.

When `base.model` is present, WALDO selects its explicitly requested completed
run or its latest completed run with real weights. If it has no such run, WALDO
uses the model's verified pulled origin. WALDO pins the parent model ID, run ID,
run BOM hash, weight hash, and size, then hard-links or copies trained parent
weights into the destination as `base/model.safetensors`. The new model holds
the documents behind its base in `LINEAGE.json`, so the base can later be
deleted without losing its history
([ADR 0084](adr/0084-record-model-lineage.md)). A model composed before
`LINEAGE.json` existed has none, so its history reaches only as far as its
bases still exist. `base.source` instead
accepts a pinned supported external source and uses the same verified importer
as `model pull`. In every mode WALDO verifies artifacts and exact architecture
equality, and a compose never mutates its base model.

WALDO resolves and hash-verifies every stage and creates the active model at
`<model.root>/<name>` when absent. When the name already exists, its normalized
architecture and tokenizer hash must exactly match the compose; a mismatch is
refused with guidance to use a new model name. WALDO removes corpus paths
already present in that model's completed run BOMs, then appends stages for
the remaining paths without replacing the model. If no paths remain, WALDO
does not infer completion from path history alone: the final successful run
lineage must also match every requested stage, including its order, filter,
conversation transform, corpus selection, and resolved training parameters.
The current published model artifacts are hash-verified as part of this check.
Only then is the model unchanged; otherwise WALDO refuses to
silently treat the changed compose as complete and directs the operator to use
a new model name. Corpus reuse itself remains path-level, not record- or
shard-level delta detection. Durable transaction metadata beneath
`<model.root>/.waldo-compose` pins the compose, every corpus BOM, the model ID,
and the starting run ordinal.

For `--hostfile` runs, WALDO performs this local completion check before
probing or staging secondary hosts. A verified no-op therefore has no remote
side effects.

Passing `--audit` audits every materialized stage before the transaction starts.
Interactive terminals receive byte-level materialization progress; redirected
logs receive one completion line for every shard. The optional audit is shown
as a separate phase. Default deterministic held-out selection computes bounded
candidate positions from row counts pinned by the corpus BOM and directly reads
only those rows before backend selection; it does not enumerate the corpus.
Legacy exact lowest-hash policies enumerate eligible rows and report shard and
record progress. The optional
`contiguous-tail-v1` policy instead requires exactly one eligible text row and
pins a UTF-8 byte offset that keeps its prefix in training and its suffix in
evaluation. While a compose is running,
ordinary `model list` and `model summary` operations see its current state at
the standard model path.
After Ctrl-C or process loss, repeating the exact command discovers the active
model, marks an abandoned running attempt interrupted, and resumes the same
stage and run from its newest verified checkpoint. Different inputs are refused
while that transaction is unfinished. Completed-path skipping is disabled for
an unfinished transaction so its checkpoint selection remains exact. A failed
attempt with a complete verified checkpoint is retained and resumable; a failed
attempt without one remains terminal and is restarted as a new run.

## Durable layout

```text
<model.root>/<name>/
├── PLAN.json
├── MODEL.json
├── MODEL-BOM.json
├── ORIGIN-BOM.json        # pulled/external-origin models only
├── origin/artifacts/      # one normalized, verified starting checkpoint
├── base/model.safetensors # trained managed-model parent only
└── runs/
    └── 0001-<stage>-<run-id>/
        ├── RUN-BOM.json
        ├── PREFLIGHT.json
        ├── RUN.json
        ├── TELEMETRY.csv
        └── artifacts/
            └── checkpoints/
                └── step-00000500/
                    ├── model.safetensors
                    ├── optimizer.safetensors  # MLX
                    ├── runtime.pt              # PyTorch/TorchTitan
                    └── state.json
```

- `PLAN.json` content-identifies the immutable architecture and local model
  name plus either an external origin BOM or a trained-parent pin. The parent
  pin names the model and run and hashes both the run BOM and copied weight
  artifact. `MODEL.json` and `MODEL-BOM.json` repeat that lineage. Adding
  training does not change model identity.
- `RUN-BOM.json` embeds the hash-pinned corpus OpenWALDO BOM and pins
  architecture, backend, objective, parameters, and execution environment
  before launch. It also pins `PREFLIGHT.json`, which records the exact
  held-out row selection, any partial-record byte split, any available exact
  row-selection accounting, and any epoch-derived optimizer-step count. An exact
  retry reuses that verified result instead of repeating its indexed reads (or
  a legacy exact scan); a
  changed corpus, filter, tokenizer, architecture, or stage rebuilds it.
  Runs created before this artifact existed remain valid and perform the scan.
  With `--audit`, the run BOM additionally carries each embedded shard
  BOM and its independent SHA-256, or explicit legacy/deep validation status.
- `RUN.json` moves atomically through `planned`, `running`, and exactly one of
  `complete`, `failed`, or `interrupted`. It separates verified partial
  progress from a complete observation and records every resume attempt.
- Once a model is published beneath `model.root`, failed and interrupted work
  remains visible and inspectable. Training never replaces or removes it;
  removal requires explicit `model rm`.
- `TELEMETRY.csv` is an append-only, spreadsheet-ready event and scalar time
  series. Its stable columns record UTC observation time, attempt-relative
  elapsed time, run and stage identity, event and state, optimizer progress,
  loss, held-out loss and perplexity, throughput, ETA, and the human message.
  Resume attempts append to the same file with a new attempt number.
- `model summary` snapshots this durable state for a deterministic, read-only
  health assessment. `advisor` is an interactive assistant grounded in
  the saved compose, run history, refreshed telemetry, and a compact inventory
  of every corpus in the configured index. It can propose a follow-up compose,
  but WALDO validates all corpus paths against that index and asks before
  updating the separate advisor draft. For a model name that does not exist,
  it interviews the operator, creates a validated compose, and separately asks
  before starting the build. It does not send weights, training records, or
  corpus text or alter an existing source model.
- Every distinct compose is archived as ordered YAML beneath `composes/`, using
  `0000-<name>.yaml`, `0001-<name>.yaml`, and so on. `COMPOSE.json` remains the
  canonical compatibility record. Exact transaction resume deduplicates the
  archive rather than recording the same compose twice.
- Advisor edits to an existing working compose require a new-revision versus
  update choice. New revision is the default for architecture/base changes and
  whenever the working compose matches an archived compose. Archived model
  composes are never edited.
- `model continue <name>` normally requires an interrupted transaction. It also
  recovers a run left marked `running` when a failure such as a full filesystem
  prevented WALDO from persisting the terminal state and transaction. WALDO
  first verifies that no process owns the compose lock, then loads the latest
  archived compose and enters the normal verified-checkpoint resume path.
- Hostfile runs use that same resume contract. WALDO copies the verified
  checkpoint into `lookaside.scratch` at an identical absolute path on every
  host, restores model, optimizer, RNG, and corpus-consumption state on all
  ranks, and removes the temporary copies when the launcher session ends.
- Advisor sessions append schema-1 JSONL records to `advisor/CHAT.jsonl`.
  Advisor-started builds enqueue provider analysis at checkpoint boundaries;
  provider latency does not block training. Completed assessments are persisted
  and included with compact run and compose history in later chats.
- `MODEL-BOM.json` aggregates run-BOM hashes, terminal states, backend and
  simulation identity, observation hashes, and artifact hashes. Its
  `path_base` is `model-root`: every `run_bom` and artifact `path` resolves
  from the directory containing `MODEL-BOM.json` in a managed model, or
  `BOM.json` in a model export. Paths are portable and never contain a
  machine-specific model root.
  Those run-BOM hashes transitively pin every shard BOM without duplicating
  the full shard evidence in the aggregate model document.
  `current_run_id` selects the newest complete, non-simulated run containing
  real weight artifacts; earlier simulated and real runs remain visible as
  provenance. Before such a run exists, `current_origin_sha256` selects the
  verified downloaded starting checkpoint.

Every aggregate artifact has a role such as `weights`, `configuration`,
`tokenizer`, or `simulation`. `model export` rewrites any accepted legacy
schema-1 aggregate BOM into this unambiguous form and verifies the bytes,
sizes, and SHA-256 hashes of terminal and checkpoint artifacts before
publishing the exported directory.

Machine-local index roots and cache paths never enter identity. Run BOMs retain
logical index paths, manifest and shard hashes, licenses, source evidence, and
the index Git identity when available.

## Resource forecast

```bash
waldo model forecast model.yaml
waldo model forecast /path/to/waldo-index/core/books
waldo model forecast core/books science/papers
waldo model forecast model.yaml --compare-hosts
```

A compose supplies exact architecture and training budgets. Direct index paths
resolve a deduplicated selection, recommend the largest model rung supported by
roughly 20 tokens per parameter, and forecast one pass. Forecast creates no
model or run state. Human forecasts report the derived approximate parameter
count in both compact and exact form; JSON exposes the same value as
`approximate_parameters`. WALDO reports missing or empty compose files as input
errors rather than treating their filenames as corpus paths. Logical corpus
selections use the normal configured-index refresh before resolution.

By default the forecast resolves the same MLX, PyTorch, or TorchTitan harness
that training would use, compares the workload with the current host's memory,
and reports `Ready: yes` or explains why it is not ready. A matching catalog or
observed-run profile also supplies an approximate duration. Backend discovery
or local readiness failure does not discard the workload forecast. When the
workload exceeds local memory, WALDO recommends remote compute with sufficient
usable memory. A workload larger than every dated catalog configuration still
returns its conservative resource forecast instead of failing.

`--compare-hosts` additionally shows fitting catalog configurations from
slowest to fastest:

```text
PARAMETERS:  9.5M (9,543,210)
TOKENS:      1.0B

GPUS  MFR     ACCELERATOR                    MEMORY/GPU  APPROX. TIME
   1  Apple   M4 Max 40-core GPU                 128 GB       48 days
   8  NVIDIA  H100 SXM                           80 GB       44 hours
```

The estimate uses planned tokens, approximate parameters, sharded optimizer
state, full physical-batch activations and vocabulary logits, device headroom,
and conservative effective throughput from a versioned hardware catalog. It
does not assume activation checkpointing or split a declared batch across FSDP
ranks. WALDO also verifies completed, non-simulated
runs beneath `model.root` and measures their active attempt time. Evidence is
aggregated only for the exact accelerator model and GPU count observed; that
row uses measured throughput, while every unmatched row retains its dated
catalog value and overhead. Human output states when local calibration is
applied. JSON includes local readiness and omits comparison configurations
unless `--compare-hosts` is given. The comparison includes the formula, source
per row, unrounded inputs, aggregate run count, measured seconds and FLOPs, and
a hash of the contributing evidence.

## Backend boundary

Before changing a compose tokenizer, train and inspect a bounded candidate:

```text
waldo model train-tokenizer core/common-pile/wikimedia \
  core/common-pile/pressbooks science/plos \
  --output composes/tokenizers/foundation-16k.json \
  --vocabulary-size 16000 --sample-bytes 268435456
```

The command requires every selected corpus to pass the distributable gate,
pins the complete corpus BOM and deterministic balanced sample identity,
trains ordered byte-level BPE merges, and reports bytes per token beside
`r50k_base`. Select an approved candidate from a compose with
`tokenizer.artifact_path`; WALDO validates and embeds the artifact so multi-host
training and inference use the same bytes. The resulting artifact remains a
candidate until domain compression and capability tests approve it.

A model compose can instead declare `architecture.tokenizer.training`. In that
form, `model forecast` validates the tokenizer recipe without executing it and
`model train` performs tokenizer sampling, training, vocabulary-size checking,
and the declared r50k token-inflation gate before model initialization. The
resolved artifact and its producing recipe are embedded in the immutable model
architecture before any multi-host training plan is published.

Create a pinned evaluation BOM from a reviewed definition and index selection:

```yaml
kind: waldo-evaluation-definition
schema: 1
name: core-v1
task: multiple-choice
split: test
corpora: [evaluation/core-v1]
metrics:
  - {name: accuracy, direction: max, threshold: 0.50}
contamination:
  max_exact_records: 0
  max_fuzzy_records: 0
  fuzzy_ratio: 0.80
  shingle_words: 13
```

```text
waldo model evaluation-bom core-v1.yaml core-v1.bom.json
waldo model gate conversation2 core-v1.bom.json core-v1.results.json core-v1.gate.json
```

The evaluator-owned results file uses kind `openwaldo-evaluation-results`,
schema 1, the evaluation BOM SHA-256, and a `results` array of metric/value
pairs. The gate scans every corpus in the model's training closure, inherited
ones included, for exact and fuzzy overlap, and fails promotion on
contamination or threshold errors. A model with incompletely recorded history
cannot be gated, and simulated runs can never pass. That includes any model
whose weights descend from one trained outside WALDO, such as a fine-tune or a
merge of an open-weight Hugging Face model: what that base was trained on isn't
recorded, so contamination can't be ruled out. Models trained from scratch, and
those built on WALDO releases with a complete history, can be gated.

Model composes never select MLX, PyTorch, TensorFlow, or TorchTitan. Before a
run is written, the environment-aware resolver chooses an adapter and records
its immutable identity, framework, runtime, host, accelerator, node count, and
world size in the run BOM. Every adapter receives the same architecture,
hash-pinned BOM, resolved training profile, deterministic canonical-record stream,
artifact directory, and progress sink. Adapters never parse Parquet or choose
record order. An embedded worker communicates through schema-1 NDJSON: a begin
frame, record frames from a shuffle bounded by both record count and retained
bytes, an end frame, then typed progress,
checkpoint, evaluation, completion, or error output frames.
Human-readable training progress includes a remaining-time ETA after the
startup sample; JSON progress exposes the underlying `eta_seconds` value.
Workers report progress at the first step, the last step, and every 1% of
planned steps. When a long run goes more than 300 seconds without a report,
the worker also sends a heartbeat: an ordinary progress event with the same
fields. `WALDO_PROGRESS_HEARTBEAT_SECONDS` sets that interval, and `0` turns
the heartbeat off. `waldo model advisor` treats more than ten minutes without
telemetry on a running model as a reason to inspect it, so keep the interval
under 600 seconds. A resume first replays the steps it already trained without
reporting, so the first progress line follows the end of that replay.
After a resume, `tokens_per_second` and `eta_seconds` are measured from the end of
the first trained step, so neither replaying the record stream up to the checkpoint
nor that step's one-time start-up cost distorts them. A progress row that lands on
that first step reports 0 tokens/s and no ETA.

On a laptop, `WALDO_GPU_THROTTLE` keeps MLX training cool and quiet: `0.25`
caps training steps, optimizer updates, and held-out scoring to about 25% of
wall-clock time, idling the GPU between them, and `model chat` generation
likewise. It is the ceiling for the life of the worker. Under it,
`waldo config set gpu.throttle` moves the budget while the worker runs, which
rereads it at most every 30 seconds; `0` pauses at the next step, and says so,
until the budget is raised again, and `waldo config unset gpu.throttle` returns
to the ceiling:

```bash
WALDO_GPU_THROTTLE=0.5 waldo model train small core/books
waldo config set gpu.throttle 0.25   # cooler, from another terminal
waldo config set gpu.throttle 0      # pause
waldo config unset gpu.throttle      # back to 0.5
```

Only the MLX workers throttle; PyTorch and TorchTitan ignore both settings.

The MLX, PyTorch, and TorchTitan adapters embed their worker source in the
WALDO binary while using the machine's explicit Python framework runtime. They
implement rotary
grouped-query attention, RMS normalization, gated feed-forward blocks, byte
tokenization, continuous-EOS packing, AdamW with warmup and cosine decay, real
loss/gradient updates, checkpoint and terminal Safetensors, progress,
training-loss metrics, deterministic held-out loss/perplexity, complete
optimizer/runtime checkpoint bundles, exact resume, and observed token totals. Their internal tensor names
and shapes are identical, so verified WALDO weights can continue across those
frameworks. A later run verifies and initializes from the most recent
non-simulated terminal `model.safetensors`; its source run and weight hash are
pinned in the new run BOM. Instruction tuning and chat templates remain
separate work.

TorchTitan uses WALDO's same PyTorch model and optimizer implementation but
launches it through `torch.distributed.run`. Global rank zero receives WALDO's
deterministic, pre-tokenized schema-1 stream and broadcasts it to every rank
through NCCL. TorchTitan constructs a global device mesh and PyTorch FSDP2 shards
model parameters across every rank. All ranks participate when gathering
checkpoints, optimizer state, runtime random state, and terminal weights; only
global rank zero writes and reports the portable full artifacts. Multi-node
rendezvous, rank-0 hostfile launching, and Fuzzball generic multi-node
environment discovery are supported. Broader scheduler integration, elastic
restart, and tensor/pipeline parallelism remain later orchestration work. See
[Multi-host training](MULTI-NODE-TRAINING.md) for the current cluster contract
and operator procedure.

NeMo/Megatron and native sparse-MoE execution are planned, not current
behavior. WALDO will remain the lifecycle and provenance control plane while a
separate adapter owns native architecture construction, distributed topology,
training, and distributed checkpoints. The prepared-data boundary, native
artifact sets, reference B200 host, and acceptance gates are defined in the
[Foundation, post-training, and sparse-MoE plan](FOUNDATION-MOE-PLAN.md).

## External record compatibility

ADR 0093 extends the native schema-1 record types with the kinds
`waldo-external-model-plan`, `waldo-external-model`,
`waldo-external-training-run`, and `openwaldo-external-bom` (native `model` and
`training-run` subjects). Inspection, lineage and closure readers recognize
these kinds before decoding opaque architecture or hashing. Single-process external training, continuation, step-zero evaluation and
same-trainer base initialization use these records. External export/import
preserves these records and opaque weights. Distributed torchrun execution uses
the same lifecycle records, strict resume boundary and native hostfile/Fuzzball
coordination; see [the protocol](EXTERNAL-TRAINER-PROTOCOL.md#distributed-launch).

The plan pins trainer source, selected environment, optional tokenizer
identity, architecture and trainer-parameter schema hashes, opaque architecture,
output profile, corpus BOMs and each stage's resolved
`parameters.external_trainer_parameters` plus
`external_trainer_parameters_sha256`. Source pins include repository, commit,
path, tree and manifest SHA-256. Environment identity contains name, kind,
lock SHA-256 and interpreter version; host and launch facts are run evidence.
Plans embed the exact architecture and parameter schema documents alongside
their hashes. Offline inspection validates the opaque architecture and resolved
trainer parameters against those pinned schemas without executing trainer code.

Runs retain native corpus, initialization, evaluation and lifecycle fields.
`execution.external` owns external batch decomposition and launch/environment
observations. Published launch paths use `$SOURCE`, `$ENV` and `$HOME`; unknown
environment keys and credentials in launch arguments are refused. Resume keeps
one immutable run BOM and requires exact parameters and execution evidence,
without segmented execution BOMs or native token-source corrections.

External completed runs require exactly one terminal
`artifacts/model.safetensors`; sharded output is unsupported. Model BOMs retain
native run paths/hashes, parent pins and artifact roles. Old inspection readers
refuse the external kinds, and old exported-provenance readers cannot reproduce
the canonical hash after discarding the external fields. Native serialization
and identities remain unchanged.

For `output: huggingface`, completion requires published `config.json` with a
non-empty string `model_type` and `tokenizer.json`, in addition to the weights.
Missing files, invalid `model_type` and remote-code hooks fail with
`artifact-integrity`. Go does not check a list of Transformers architectures;
actual loading is proven only by the reference trainer E2E. The `safetensors`
profile retains its existing checks and makes no loader promise.

### Pinned application source and environment primitives

`internal/model/application` resolves HTTPS repositories at full lowercase
40-hex commits, verifies the Git objects and read-only checkout on every reuse,
and records the selected subtree and exact manifest hash. Credentials, queries
and fragments are rejected before acquisition and record validation. Schema-1
records can represent 64-hex Git pins, but acquisition currently refuses
SHA-256 Git repositories explicitly. Symlinks and submodules are unsupported.

Manifests declare `resolve`, `train`, `evaluate` (trainers) or `serve`
(tokenizers), with no `probe`. `schemas.architecture` and `schemas.parameters`
name trainer schema files; tokenizers use `schemas.configuration`. Paths must
be rooted regular files. Trainer `output` defaults to `safetensors` and also
accepts `huggingface`. Static schema validation, single-process lifecycle execution and tokenizer
application codecs are implemented;
source acquisition does not execute application code.

`internal/model/pythonenv` installs selected PEP 751 `pylock.toml` (or
`pylock.<name>.toml`) environments from hash-pinned HTTPS wheels only, using
an explicitly trusted Python 3.11+ interpreter with pip 22.3+. It verifies the
exact interpreter version, platform selection, installed RECORDs and complete
file inventory without importing application packages. No source builds,
editable installs or inherited system packages are accepted.

Reuse rejects foreign-owned or group/world-writable entries and unverified
`.pyc` files. A receipt digest in the cache's separate, owner-controlled
`.receipts` directory anchors the installation inventory; rewriting an entry's
receipt cannot attest modified bytes. A lock serializes publication. An
interrupted publication fails closed and requires explicit removal of the
orphan receipt before rebuilding. Run applications with bytecode writes
disabled; existing bytecode is rejected, not repaired. These checks detect
corruption and faulty trainers, not malicious code running as the operator.

External attempts retain native run IDs and immutable run BOMs. `RUN.json`
records verified checkpoint-manifest references and evaluation history under
`external`. Bundles and the consumption ledger are outside the trainer HOME.
Resume revalidates every checkpoint file, parameters, environment and execution
fact before handing off state; a mismatch never creates a replacement run.

Reference applications must qualify checkpoint continuation and selected-artifact
reload independently of the fixture lifecycle tests. See the
[trainer-writing guide](WRITING-EXTERNAL-TRAINERS.md); a fixture pass does not
qualify arbitrary frameworks or accelerator configurations.
