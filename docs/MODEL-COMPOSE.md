# Model compose guide

A model compose is a strict, portable YAML or JSON document that declares a
model architecture and one or more ordered training stages. Use one when WALDO
must create a model, train several stages as one resumable transaction, or
preserve an exact experiment for later review.

The compose does not select MLX, PyTorch, TorchTitan, particular GPUs, paths,
credentials, or other machine-local policy. WALDO selects a compatible backend
and physical topology on the machine that runs the compose. A stage may request
a portable parallelism strategy, but `auto` is the default.

```bash
waldo model forecast composes/0001-babble.yaml
waldo model train babble composes/0001-babble.yaml
```

`forecast` is read-only. `train` creates the named model when it does not
exist, or appends the declared stages when the existing model has exactly the
same architecture.

### Optional exact tokenizer measurement

Use `--measure-tokenizer` when testing a tokenizer or qualifying a new
tokenizer/corpus combination:

```bash
waldo model forecast model.yaml --measure-tokenizer
```

This is an exact full-corpus analysis, not a normal training prerequisite. It
materializes every selected shard, applies the compose filters and held-out
partition, and tokenizes every eligible record. WALDO reports tokenizer
fertility, record-length percentiles, context fit, packing boundaries, exact
source exposure, and effective corpus passes. Runtime therefore scales with
the complete selected text volume and can be substantial for large corpora.
The ordinary `forecast` command remains the fast metadata-based forecast. Do
not routinely run `--measure-tokenizer` before `model train`: the measurement
artifact is not currently consumed by training, so that workflow scans the
corpus twice. The former ambiguous name `--preflight` now fails immediately
with this guidance instead of starting the expensive scan. Structured output
places the result under `tokenizer_measurement`.

Forecasts calculate fixed-token stages immediately. Epoch-driven stage sizes
depend on the selected index revision, filters, held-out records, tokenizer,
and objective, so their exact tokens, steps, and added runtime are reported
during training preflight rather than guessed.

Forecast JSON includes a versioned `forecast.fitness` object. It decomposes
WALDO's exact bias-free RoPE/RMSNorm/GQA/SwiGLU architecture, reports both
conventional `6ND` and architecture-aware compute approximations, separates
memory components, and shows batch arithmetic for compatible world sizes.
Corpus-dependent fields explicitly say `requires-corpus-preflight` (the stable
JSON compatibility value) until `--measure-tokenizer` has scanned the selected
immutable corpus with the selected tokenizer. The
forecast refuses empirical loss prediction when comparable run evidence is
absent; it never treats a token/parameter ratio as a capability promise. The
formulas and evidence policy are specified in
[`MODEL-TRAINING-FITNESS.md`](MODEL-TRAINING-FITNESS.md).

## Why the profile is called causal pretraining

The name is **causal**, not casual. In causal language modeling, the model
predicts each next token using only the tokens that precede it. Future tokens
are masked. This left-to-right objective is what makes the resulting base model
able to continue a prompt.

`pretrain` in the profile name describes the general data-ordering and training
contract. It does not make the stage label `type: pre-training` mandatory; the
currently executable objective is the same for every accepted stage type.

## Complete annotated compose

This example shows every schema-1 field. The optional `base` block is commented
out because it is valid only when the named model has compatible verified
weights.

```yaml
kind: waldo-model-compose
schema: 1

# Optional: choose one base form, never both.
# base:
#   model: conversation
#   model_id: <optional-expected-model-id>
#   run_id: <optional-completed-run-id>
#   run_bom_sha256: <optional-run-bom-sha256>
#   artifact_sha256: <optional-checkpoint-sha256>
#   artifact_bytes: <optional-checkpoint-size>
#   origin_sha256: <expected-origin-bom-sha256> # optional assertion
#
# Or acquire a supported external origin directly. With this form only,
# architecture may be omitted and inherited from the verified origin.
# base:
#   source: huggingface://organization/model@<commit>

# Optional: declare the exact inference-time dialogue format learned by the
# model. Omit this block for raw causal continuation.
interaction:
  template: user-assistant-v1
  tools: true # optional; enables the model-level tool interaction contract

architecture:
  family: decoder-transformer
  context_tokens: 2048
  vocabulary_size: 50259
  hidden_size: 768
  intermediate_size: 2048
  layers: 12
  attention_heads: 12
  key_value_heads: 4
  dropout: 0.1
  tie_embeddings: true
  parameter_dtype: bfloat16
  tokenizer:
    name: tiktoken/r50k_base
    revision: tiktoken-r50k-base

stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    filter:
      main_content: true
      exclude:
        repetitive_content: true
        boilerplate_content: true
        licenses: [CC-BY-NC-*]
    corpora:
      - path: core/books/gutenberg
        weight: 1
        filter:
          languages:
            include: [en]
          date:
            from: "1900"
      - path: core/common-pile/wikimedia
        weight: 2
        filter:
          sources:
            exclude: [deprecated-*]
    parameters:
      profile: causal-pretrain-weighted
      tokens: 1966080000
      batch_size: 32
      gradient_accumulation_steps: 4
      sequence_length: 1024
      learning_rate: 0.0002
      seed: 42
      weight_decay: 0.15
      warmup_steps: 600
      checkpoint_every: 6000
      evaluate_every: 6000
      shuffle_buffer_records: 32768
      shuffle_buffer_bytes: 1073741824
      evaluation_fraction: 0.01
      evaluation_max_records: 512
      evaluation_max_bytes: 16777216
```

Unknown fields and additional YAML documents are rejected. JSON uses the same
field names and structure.

`batch_size` is the global number of packed sequences contributing to one
optimizer step. Optional `gradient_accumulation_steps` defaults to 1 and must
divide `batch_size` exactly. Each physical global micro-batch is
`batch_size / gradient_accumulation_steps`; the selected distributed world
size must divide that value evenly. Schedulers, checkpoints, `steps`, and token
budgets count optimizer steps, never micro-batches.

For shared-plan multi-node training, WALDO mirrors and verifies corpus objects
once per node, prepares deterministic sequence partitions in the node
coordinator, and distributes them only to local ranks. Do not configure a
separate corpus mirror per GPU. NFS is suitable for the small rendezvous plan,
but it is not the default training-data path. Launcher-stream compatibility
runs retain global-rank-zero broadcast and record that fallback in the run
BOM.

## Top-level fields

| Field | Required | Value | Meaning |
| --- | --- | --- | --- |
| `kind` | yes | `waldo-model-compose` | Identifies the document as a model compose. |
| `schema` | yes | `1` | Selects the compose schema. |
| `base` | no | object | Optionally initializes a new model from verified managed or external weights. |
| `architecture` | normally | object | Defines immutable model structure and tokenizer identity. It may be omitted with `base.source`, in which case WALDO inherits the verified source architecture. |
| `interaction` | no | object | Declares a versioned inference-time prompt contract. Omit it for raw causal continuation. |
| `stages` | yes, unless `base.merge` creates the model | list | Ordered training stages. Stage names must be unique. |
| `join` | no | object | Makes the compose a distributed run's file, read only by `waldo model join` ([Model join](MODEL-JOIN.md)); every other command ignores it, and it is no part of the compose's identity. |

### Interaction fields

Schema 1 supports `interaction.template: user-assistant-v1` and
`interaction.template: chatml-v1`. The former renders each turn as:

```text
User: <message>

Assistant: <response>
```

`chatml-v1` uses versioned `<|im_start|>` and `<|im_end|>` textual framing.
Conversation ingestion does not select either template. `waldo model chat`
maintains the selected transcript across interactive turns and
stops generation before the model begins a new `User:` turn. The interaction
contract is stored in the immutable model plan, model record, and model BOM.
It changes model identity but not parameter count. Models without an
interaction block retain raw causal-continuation behavior.

`interaction.tools: true` declares tool use once for the model, independently
of any corpus path. WALDO then accepts tool definitions in structured
conversation records, records the effective capability in training BOMs, and
automatically translates the same interaction contract into every supported
release format. Tool-enabled interaction requires an assistant-response stage
that supervises assistant messages. Omit `tools` for an ordinary conversational
model; never repeat it under an individual stage.

For schema-1 compatibility, WALDO still accepts the former
`stages[].conversation.tools: true` spelling and normalizes it to the same
model-level contract. New composes should use only `interaction.tools`.

### Base fields

| Field | Required | Value | Meaning |
| --- | --- | --- | --- |
| `model` | exactly one of `model`, `source`, or `merge` | `^[a-z0-9][a-z0-9._-]{0,63}$` | Names a managed model with a verified completed checkpoint or pulled origin. |
| `source` | exactly one of `model`, `source`, or `merge` | pinned model source | Acquires a supported external model through the same verified importer as `model pull`. Schema 1 accepts `huggingface://organization/model@<commit>`. |
| `origin_sha256` | no | SHA-256 | Asserts the expected origin BOM. WALDO always resolves and pins the actual value. |
| `model_id` | no | model ID | Asserts the identity of a managed base. WALDO fills it during resolution. |
| `run_id` | no | run ID | Selects a completed run. When omitted, WALDO resolves the latest completed run with real weights. |
| `run_bom_sha256` | no | SHA-256 | Asserts the selected run BOM. WALDO fills it during resolution. |
| `artifact_sha256` | no | SHA-256 | Asserts the selected checkpoint bytes. WALDO fills it during resolution. |
| `artifact_bytes` | no | non-negative bytes | Asserts the selected checkpoint size. WALDO fills it during resolution. |
| `merge` | exactly one of `model`, `source`, or `merge` | two or more `{model, weight}` | Averages managed models into a merged origin. `weight` is optional and must be given for every parent or none; weighted parents contribute in proportion. |
| `outer` | no; only with `merge` | `{method, momentum, learning_rate, previous, carry_momentum}` | Steps from `previous`, the model the parents trained from, by the merge's update instead of taking the mean: DiLoCo's outer optimizer. See [Outer step](#outer-step). |

## Base initialization

`base` controls the weights used to initialize a model before its first stage.
It does not name the destination model; the destination is the first argument
to `waldo model train`. A compose supports four initialization modes:

| Compose declaration | Initial weights | Architecture rule |
| --- | --- | --- |
| no `base` | Newly initialized weights | `architecture` is required. |
| `base.model` | Verified completed checkpoint from a named managed model, falling back to its origin when it has no completed run | `architecture` may be omitted and inherited; when present, it must exactly match. |
| `base.source` | Verified origin weights acquired from an external source | `architecture` may be omitted and inherited; when present, it must exactly match. |
| `base.merge` | The weighted mean of two or more managed models that share an ancestor | Every parent must have the same architecture, which the compose inherits. |

`model`, `source`, and `merge` are mutually exclusive. A base initializes the destination
model and is never mutated by its training. For a trained managed base, WALDO
resolves the latest completed run containing real weights unless `run_id` is
specified. It verifies and persists the parent model ID, run ID, run BOM hash,
artifact hash, and artifact size. The destination hard-links or copies those
weights to `base/model.safetensors`, so it remains usable if the parent is later
changed or removed. For an origin base, `origin_sha256` is an optional
fail-closed assertion against the canonical origin BOM hash; WALDO always pins
the resolved hash.

### Named managed base

```yaml
base:
  model: conversation
  # run_id: <optional-completed-run-id>
  # artifact_sha256: <optional-checkpoint-sha256>
```

The compose may omit `architecture` and inherit it from the named model. When
present, the complete architecture must exactly match. Use this form when the
base should be visible to `waldo model list` and independently inspectable with
`waldo model summary conversation`. Resolution turns the inherited architecture
and omitted pins into immutable values before training starts.

### Merged base

```yaml
kind: waldo-model-compose
schema: 1
base:
  merge:
    - model: contributor-a
      weight: 472344
    - model: contributor-b
      weight: 477616
```

Averaging weights is meaningful only for models trained from common weights,
so WALDO fails closed unless the parents share an ancestor
([ADR 0085](adr/0085-merge-models-with-a-common-ancestor.md)). WALDO walks each
parent's history ([ADR 0084](adr/0084-record-model-lineage.md)) as git walks
commits, by weights hash, and finds the merge-base: the common ancestors no other
common ancestor descends from. Every step from each parent down to the
merge-base must be in its history, with no gap and no model that starts there
from scratch or from an outside release, and every earlier merge above it must
have parents that reach a common ancestor too: a family never merges in a model
from outside it, but a merge can merge again with its own parents. Below the
merge-base, gaps are only recorded. Merges accept models with `bfloat16` or
`float32` parameters, whether their tokenizer is the byte tokenizer or a trained
one.

WALDO computes every new merge from the parents' weights and writes it as an
origin under the model root's `.merges` directory, named by the hash of its
`MERGE.json`, so the same merge is built once. `MERGE.json` (`waldo-model-merge`,
schema 1) records the method (`mean-f32-v1`, or `weighted-mean-f32-v1` with
weights: float32 accumulation from +0 in parent order, rounded to nearest
even, with subnormal results as IEEE float32 computes them and any NaN written
as the one NaN `0x7fc00000` (bfloat16 `0x7fc0`), so every machine writes the
same bytes; weights must be
normal, finite float32 values, and a merge fails if the average overflows
float32) and each parent by the run or origin BOM that made its weights, its
weights hash, and `share` (its compose `weight`), sorted by weights hash. It
names no models or places, so everyone who merges parents recorded the same way
writes the same bytes and the same weights; licenses come from the parents'
BOMs in their history. The merged origin's source is provider `merge` at that
hash, and its `LINEAGE.json` holds `MERGE.json` and every parent's history, so
the parents can be deleted. A compose with `base.merge` may have no stages: the
destination is then the merged model itself, usable for chat, export, or as
another compose's base. With stages, the merge initializes training like any
origin. Once the model exists, the same `base.merge` resolves to the merge it
was built from while each parent's name still holds the weights that were
averaged, or a model that trained on from them; otherwise the compose is
refused before anything is merged. Repeating a merge-only compose is a verified
no-op until the model runs a stage, and appending stages continues the same
model.

### Outer step

```yaml
base:
  merge:
    - {model: unit-a, weight: 11173888}
    - {model: unit-b, weight: 11173888}
  outer:
    method: diloco-nesterov-f32-v1
    momentum: 0.9
    learning_rate: 0.7
    previous: round-3
    carry_momentum: true
```

With `outer`, the merge treats the parents' mean as an update from `previous`,
not as the new weights (DiLoCo's outer step, Nesterov momentum;
[ADR 0092](adr/0092-step-a-merge-from-its-base-with-an-outer-optimizer.md)). For each
weight, with `mean` the merge's float32 mean before it is rounded to the
parameter dtype, and `m` the momentum:

```
delta = previous - mean
m     = momentum * m + delta
merge = previous - learning_rate * (momentum * m + delta)
```

in float64, each multiply rounded by an explicit conversion, so every machine
writes the same bytes; the merge is then rounded to the parameter dtype and `m`
to float32. `momentum` is at least 0 and below 1, `learning_rate` above 0 and
at most 2; at 0 and 1 the weights are the plain mean's. Where a parent or
`previous` holds NaN or Inf, there's no step: the weight is the plain mean's
and its `m` 0. Every parent must have
trained from `previous`: its current weights must be in each parent's history,
or the compose is refused before anything is merged. `m` starts at 0, or, with
`carry_momentum`, at the momentum `previous`'s own outer step left, which it
must have. The merged origin holds `m` as `origin/artifacts/momentum.safetensors`
(role `outer-momentum`, one float32 tensor per weight tensor), so a model
composed from the merge carries it to the next round's step. `MERGE.json` is
then schema 2, and adds
`outer: {method, momentum, learning_rate, previous: {weights_sha256,
momentum_sha256}}`, with no `momentum_sha256` when `m` starts at 0. A waldo from
before the outer step ignores both and reads such a merge as its plain mean. A
step from
other weights or another momentum is another merge. Once the model exists, the
same `outer` resolves to the recorded step while `previous` still holds the
weights and momentum it stepped from.

### Direct external base

The smallest complete source-based compose is:

```yaml
kind: waldo-model-compose
schema: 1

base:
  source: huggingface://organization/model@0123456789abcdef0123456789abcdef01234567

stages:
  - name: adapt
    type: fine-tuning
    objective: causal-language-modeling
    corpora: [core/books/gutenberg]
    parameters:
      profile: causal-pretrain-shuffled
      epochs: 1
      batch_size: 8
      sequence_length: 512
      learning_rate: 0.00005
      seed: 42
```

Run it normally:

```bash
waldo model forecast model.yaml
waldo model train adapted-model model.yaml
```

The source must pin a 40- to 64-character hexadecimal commit. Branches and tags
are rejected because they can move. `forecast` downloads only repository
metadata, `config.json`, and `tokenizer_config.json`; it does not download model
weights. `train` acquires and verifies the complete origin through the same
importer as `waldo model pull`.

Private or gated Hugging Face repositories use `HF_TOKEN` or the standard
Hugging Face token file. Verified direct origins are cached beneath
`<model.root>/.origins`, reused by later composes, and excluded from
`waldo model list`. The destination hard-links cached artifacts when possible
and copies them otherwise. Its `ORIGIN-BOM.json` records the repository,
requested and resolved revisions, declared license when available, source-file
hashes, and normalized artifact hashes. When the release is a WALDO export, the
pull also fetches its `LINEAGE.json` and keeps the history in the model's own
`LINEAGE.json` ([ADR 0084](adr/0084-record-model-lineage.md)). A listed
`LINEAGE.json` that can't be downloaded fails the pull, to be run again; history
that doesn't check out is a gap with a warning.

Schema 1 currently accepts standard bias-free Llama Safetensors with
`OpenWALDOTokenizer`, vocabulary size 259, and F32, F16, or BF16 tensors—the
format produced by current WALDO Hugging Face exports. Pull also accepts the
legacy `OpenWALDOByteTokenizer` class name used by older WALDO exports; both
names identify the same byte tokenizer. A trained `waldo/byte-bpe` tokenizer
exported as `openwaldo_tokenizer.json` is restored with a matching vocabulary
size. Other tokenizers, architectures, tensor
layouts, and source providers fail before the destination model is published.
`base.source` and `model pull` intentionally share this same compatibility
boundary.

## Architecture fields

| Field | Required | Value | Meaning |
| --- | --- | --- | --- |
| `family` | yes | `decoder-transformer` | The only schema-1 architecture family. |
| `context_tokens` | yes | positive integer | Maximum token context. Every stage sequence length must fit within it. |
| `vocabulary_size` | yes | positive integer | Must match the selected tokenizer contract. |
| `hidden_size` | yes | positive integer | Transformer residual width. Must be divisible by `attention_heads`. |
| `intermediate_size` | yes | positive integer | Gated feed-forward intermediate width. |
| `layers` | yes | positive integer | Number of decoder blocks. |
| `attention_heads` | yes | positive integer | Query-head count. Must divide `hidden_size`. |
| `key_value_heads` | yes | positive integer | Key/value-head count. Must divide `attention_heads`. |
| `dropout` | no | `0 <= value < 1`; default `0` | Residual dropout applied during training and disabled during evaluation and inference. |
| `tie_embeddings` | no | boolean; default `false` | Reuses input embeddings as the output projection when true. False adds a separate output matrix. Reference composes set it explicitly. |
| `qk_normalization` | no | boolean; default `false` | RMS-normalizes rotary query and key vectors before attention. |
| `initialization` | no | `normal` or `depth-scaled`; default `normal` | Weight initialization recipe. `depth-scaled` reduces residual output projection variance by model depth. |
| `parameter_dtype` | yes | `float32`, `float16`, or `bfloat16` | Portable parameter and mixed-precision artifact declaration. Backend support is checked before training. |
| `tokenizer.name` | yes for built-ins | supported name | Selects WALDO's offline tokenizer implementation. It is populated from a trained artifact when `artifact_path` is used. |
| `tokenizer.revision` | yes for built-ins | immutable revision | Pins exact tokenizer behavior. It is populated from a trained artifact when `artifact_path` is used. |
| `tokenizer.artifact_path` | trained tokenizer only | path | Loads a `waldo-trained-tokenizer` artifact relative to the compose, validates it, and embeds it in the immutable model contract. |
| `tokenizer.artifact` (`artifact`) | resolved form only | object | Content-pinned trained tokenizer embedded by WALDO in saved compose, run-plan, and model artifacts. Authors should use `artifact_path` rather than inline this object. |
| `tokenizer.training` | compose-trained tokenizer only | object | Declares a tokenizer phase that runs before model initialization. The resolved artifact is embedded in the immutable architecture and distributed to every worker. |

The architecture determines the model parameter count. WALDO derives and
reports that count in forecasts and model summaries; it is not an independent
compose field.

### Supported tokenizer contracts

The tokenizer name, revision, and vocabulary size are one exact contract:

| Name | Revision | `vocabulary_size` | Intended use |
| --- | --- | ---: | --- |
| `byte` | `builtin-byte-schema-1` | 259 | Legacy and very small byte-token models. |
| `tiktoken/r50k_base` | `tiktoken-r50k-base` | 50259 | Compact English-oriented subword models. |
| `tiktoken/cl100k_base` | `tiktoken-cl100k-base` | 100259 | Larger multilingual and code-capable subword vocabulary. |
| `waldo/byte-bpe` | artifact revision | artifact vocabulary | Corpus-trained byte-level BPE vocabulary selected with `tokenizer.artifact_path`. |
| `waldo/bytepiece` | artifact revision | artifact vocabulary | Read-only compatibility for schema-1 artifacts; new training never creates this format. |

WALDO tokenizes the canonical Parquet stream on demand while the framework
worker is running, ensuring supported backends receive identical token IDs
without requiring a separate full-corpus preprocessing pass. A trained
artifact is expanded into the saved architecture, so secondary hosts and later
inference do not depend on a machine-local tokenizer path.

### Tokenizer training fields

`tokenizer.training` makes tokenizer creation part of the same model compose:

| Field | Required | Value | Meaning |
| --- | --- | --- | --- |
| `algorithm` | yes | `byte-bpe-v1` | Deterministic byte-level BPE trainer with all 256 bytes as fallback tokens. |
| `sample_bytes` | yes | positive integer | Maximum admitted bytes sampled evenly across selected corpus paths. |
| `seed` | yes | unsigned integer | Pins balanced record ordering. |
| `max_token_inflation` | no | `0..1`; default `0` | Maximum permitted fractional increase in candidate token count relative to r50k on the identical sample. |
| `distribution_policy` | yes | `distributable` | Requires the tokenizer corpus BOM to pass the strict distribution review. |
| `filter` | no | record filter | Global record filter for tokenizer training. |
| `corpora` | yes | non-empty unique corpus selections | Corpus paths sampled evenly. Weights are rejected because tokenizer sampling is balanced. |

The architecture's `vocabulary_size` is the requested and required artifact
size. Forecast validates this declaration without acquiring corpus objects.
Training resolves the corpus BOM, trains and checks the tokenizer on rank 0,
then persists model identity and launches model stages. A compose may instead
select a previously trained artifact with `artifact_path`, but it cannot combine
`artifact_path` and `training`. The resolved compose records the tokenizer
corpus BOM as `corpus_bom`; model architecture identity contains the resulting
artifact but excludes the producing recipe, so regenerated declarative YAML
does not change model structure.

## Stage fields

| Field | Required | Value | Meaning |
| --- | --- | --- | --- |
| `name` | yes | `^[a-z0-9][a-z0-9._-]{0,63}$` | Unique durable stage and run label. |
| `type` | yes | `pre-training`, `fine-tuning`, `alignment`, or `other` | Records the stage's intended role in provenance. |
| `objective` | yes | `causal-language-modeling` or `assistant-response-modeling` | Causal loss covers every next token; assistant-response loss supervises roles selected by a structured conversation transformation. |
| `conversation` | for assistant-response modeling and conversation shards | object | Pins `template` (`user-assistant-v1` or `chatml-v1`) and a non-empty `supervised_roles` list. It must match `interaction.template`; tool capability is declared only by `interaction.tools`. |
| `filter` | no | record filter | Applies one record-level condition to every selected corpus. |
| `corpora` | yes | non-empty list of unique scalar paths or configured corpus objects | Selects canonical corpus records for the stage. |
| `parameters` | yes | object | Declares the portable training budget and controls. |

Relative corpus values are logical paths beneath the selected WALDO index.
Absolute paths may identify another index checkout. A value written as a path
on disk (absolute, or starting with `./`, `../`, or `~/`) resolves to the
longest logical path in the index that it ends with, so per-corpus filters and
weights apply to it as to its logical path. A stage's first corpus resolves
relative paths against the current directory; later corpora resolve them against
that corpus's index root. Values select indexed corpora, never raw source
directories or exported corpus files.

Before downloading any shard, `model train` refreshes the selected index and
checks every corpus path in every stage. A failed sanity check reports all
unavailable paths with their stage names and performs no shard materialization.

Stages execute in listed order. Each completed stage produces the current
weights used to initialize the next stage. If a stage fails, later stages do
not run. Repeating the exact command after interruption resumes the durable
transaction and its latest verified checkpoint.

### Stage ordering is part of the model design

Stage order is not organizational metadata and stages are not independent.
Every stage changes the weights inherited by all later stages. Compose broad
knowledge first, domain or technical adaptation next, conversational
midtraining after that, and narrow assistant, alignment, or tool-use training
last. Later broad-data training can weaken behavior learned during earlier
conversation or alignment stages.

A safe default progression is:

1. broad foundation pretraining;
2. domain or technical midtraining;
3. conversational midtraining;
4. assistant-response or instruction fine-tuning;
5. narrow alignment or tool-use fine-tuning.

Changing the order after any affected stage has completed does not reorder the
model's existing training history. Completed work may be skipped by corpus
identity, so rerunning the edited compose is not equivalent to training it in
the new order. Start a new model from the corrected compose whenever the
relative order of completed stages changes. Resume the existing model only
when the correction affects a stage that has not yet changed its weights.

Stage `type` currently records intent; it does not select a different loss or
framework algorithm. `objective` selects executable behavior, and schema 1
supports only causal language modeling.

## Corpus selection and record filters

A `corpora` entry may remain a path string, preserving every existing
schema-1 compose:

```yaml
corpora:
  - core/books/gutenberg
```

Use the object form when a corpus needs configuration. The canonical exclusion
form is a single deny list whose conditions are ORed:

```yaml
filter:                         # stage-wide
  main_content: true
  exclude:
    repetitive_content: true
    boilerplate_content: true
    licenses: [CC-BY-NC-*, LicenseRef-Restricted-*]
corpora:
  - path: core/books/gutenberg
    weight: 2
    filter:                     # only this corpus
      languages:
        include: [en]
        include_unset: true
      sources:
        exclude: [deprecated-*]
      metadata:
        audience:
          include: [middle_school_students]
        format:
          include: [textbook]
      date:
        from: "1900"
        to: "2025-06-30"
```

| Field | Required | Meaning |
| --- | --- | --- |
| `path` | yes in object form | Logical index path, or a path on disk that ends with one. |
| `weight` | only for `causal-pretrain-weighted` | Positive integer relative token exposure. It replaces the legacy map entry for this corpus. |
| `filter` | no | Record filter local to this corpus. |
| `filter.main_content` | no | Requires the canonical main-content boolean to equal the declared value. Normally `true`; older schemas default to `true`. |
| `filter.exclude.repetitive_content` | no | Excludes rows whose schema-2 repeated-token flag equals the declared boolean. The normal policy is `true`. |
| `filter.exclude.boilerplate_content` | no | Excludes rows whose schema-2 duplicated-structure flag equals the declared boolean. The normal policy is `true`. |
| `filter.exclude.licenses` | no | Excludes rows whose normalized license, or any term of a compound license expression, matches any listed shell-style pattern. |
| `licenses` | no | Matches the canonical row's normalized license. Compound expressions are matched term by term, as described below. |
| `languages` | no | Matches the canonical row's language. |
| `sources` | no | Matches either the canonical source identifier or source name. |
| `metadata` | no | Maps canonical `meta` JSON keys to value filters. Each declared key must contain a string value and all declared keys must match. Missing, malformed, or non-string values are rejected. |
| `date` | no | Selects canonical dates that overlap the inclusive `from`/`to` interval. |
| `slice` | no | `{index, count}`, both required, with `0 <= index < count`. Keeps the records whose lowercase hex ID's SHA-256, read as a big-endian 64-bit integer from its first 8 bytes, modulo `count` equals `index` ([ADR 0086](adr/0086-deterministic-corpus-slices.md)). The `count` slices of a corpus are disjoint, near-equal in size, and stable for as long as each record's text is unchanged, so several trainings can each take a reproducible share of one corpus. Stage and corpus slices hash the same value, so declare a slice at one level only. Train each slice of a corpus into its own model: a model that completed one slice skips the corpus as already trained. |
| `include` | no | At least one shell-style, case-sensitive pattern must match. |
| `exclude` | no | Any matching pattern rejects the record and takes precedence over `include`. |
| `languages.include_unset` | no | Also retains rows with no recorded language. Known languages must still match `include`. Defaults to `false`; it is not accepted for license or source filters. |
| `from` | no | Inclusive lower date bound: `YYYY`, `YYYY-MM`, `YYYY-MM-DD`, or RFC 3339. |
| `to` | no | Inclusive upper date bound in the same formats. |

Every declared filter must contain at least one condition. Within the canonical
`filter.exclude` object, a match on any declared boolean or license pattern
rejects the row. A stage-wide
`filter` and a corpus-local `filter` are combined with AND; the local filter
cannot loosen the global one. Other filter fields are ANDed with the exclusion
decision. Missing or malformed row values do not satisfy an include or date
condition.

License patterns apply to each term of a compound license expression such as
`Apache-2.0 AND CC-BY-NC-4.0`, the form recorded for rows that declare several
upstream licenses. Terms are separated by `AND` or `OR`. A license exclude
rejects the row when it matches the whole expression or any term. A license
include must match every term, unless the include pattern is itself a compound
expression that matches the whole value. `OR` alternatives are treated like
`AND` terms, so an alternative that is not included keeps the row out. In
license patterns, `*` and `?` also match `/`. Malformed compound expressions,
including empty operands or unbalanced parentheses, do not satisfy an explicit
license policy.

The older `filter.licenses.include`/`exclude` representation remains accepted.
It cannot be combined with `filter.exclude.licenses` in the same filter.
Content-assessment filtering is applied wherever record schema 2 supplies the
declared facts. Schema-1 rows are unassessed rather than clean: WALDO retains
them, ignores only the unavailable assessment conditions, and emits a warning
that names the affected stage, shard count, and fields. Other conditions in the
same filter still apply. Assessment filters exclude complete rows; they never
redact or rewrite their text.

Filtering happens while WALDO streams canonical rows, before deterministic
held-out selection and training shuffle. The versioned effective policy is
pinned in the corpus OpenWALDO BOM, so a resume or distributed node cannot
silently train on a different subset. The BOM's manifest totals remain the
indexed reference totals; run and evaluation evidence describe actual training
consumption. If the combined filters eliminate every row from one selected
corpus, preflight warns that the corpus will contribute zero training tokens.

When an exact policy scans the rows, WALDO prints the input, included, fully
held-out, partially held-out, and skipped record counts after the successful
stage. It also prints included and skipped counts grouped by effective license,
and preserves that selection accounting in the stage preflight artifact. The
default indexed policy deliberately avoids that scan, so it reports and pins
the bounded held-out sample while actual per-corpus token consumption remains
the authoritative evidence for streamed training.
The corpus remains in the selection BOM for auditability, while observed
consumption lists only corpora that supplied positive token targets.

For `causal-pretrain-weighted`, prefer inline `weight` fields. Existing
`parameters.corpus_weights` maps remain valid for compatibility, but a stage
must use one representation or the other, never both.

## Training parameter fields

| Field | Required | Default or range | Meaning |
| --- | --- | --- | --- |
| `profile` | no | `causal-pretrain-shuffled` | Selects versioned record ordering, corpus exposure, and held-out selection. |
| `parallelism` | no | `auto` | TorchTitan placement: `auto`, `data-parallel`, `hybrid-sharded-data-parallel`, or `fully-sharded-data-parallel`. The resolved placement is pinned in the run BOM. |
| `tokens` | one training budget | positive integer | Fixed training target budget. WALDO rounds it up to a complete optimizer step, then filters, tokenizes, and packs Parquet rows while training runs until the budget is met. Cannot be combined with `epochs` or `steps`. |
| `epochs` | one training budget | `1..1000000` | Complete deterministic passes over every selected canonical record. When `steps` is omitted, WALDO derives the exact optimizer-step count after filtering and held-out selection. |
| `steps` | legacy/fixed-step budget | positive integer | Explicit optimizer steps and learning-rate schedule length. Retained for existing composes and exact fixed-step experiments; it may be combined with `epochs` as a repetition limit. |
| `batch_size` | yes | positive integer | Global number of packed sequences in each optimizer step. Multi-GPU training partitions these sequences across ranks, so the value must be at least and evenly divisible by the aggregate GPU count. |
| `gradient_accumulation_steps` | no | default `1`; exact divisor of `batch_size` | Splits the logical global batch into physical micro-batches. Each micro-batch must remain divisible by world size. |
| `compute_precision` | no | `auto`, `float32`, `float16`, or `bfloat16` | Compute autocast precision. `auto` follows `parameter_dtype`. CUDA FP16 uses persisted dynamic loss scaling. |
| `activation_checkpointing` | no | default `false` | Recomputes transformer layers during backward to reduce activation memory. PyTorch/TorchTitan only. |
| `compile` | no | default `false` | Compiles the live PyTorch/TorchTitan forward graph. The unwrapped model remains the checkpoint and export source. |
| `distribution_policy` | no | `distributable` | Selects only records whose effective license is on WALDO's reviewed distributable allowlist. Other records in the same corpus are skipped. Selected sources must carry a pinned version and license evidence; the resulting review and obligations are pinned in the run BOM. |
| `sequence_length` | yes | positive integer, at most `context_tokens` | Number of predicted token targets per packed sequence. |
| `learning_rate` | yes | finite positive number | Peak optimizer learning rate. |
| `optimizer` | no | `adamw` or `muon-adamw`; default `adamw` | Optimizer recipe. Muon applies orthogonalized momentum updates to hidden matrices and AdamW to embeddings, output heads, and vectors; it currently requires PyTorch data-parallel placement. |
| `schedule` | no | `cosine` or `warmup-stable-warmdown`; default `cosine` | Learning-rate schedule. |
| `seed` | no | default `0` | Controls deterministic shuffling, evaluation selection (unless `evaluation_seed` is set), initialization, and training randomness. Reference composes set it explicitly. |
| `weight_decay` | no | default `0.1`; `0..1` | AdamW weight decay. Explicit zero disables it. |
| `bias_correction` | no | unset (the backend's own), `true` or `false` | AdamW bias correction. The PyTorch backends always apply it and refuse `false` before anything launches. MLX applies it only when `true`; unset keeps MLX's uncorrected default, whose steps run 0.45x their size at step 1 and about 1.1x over steps 15-30 with WALDO's betas. |
| `max_grad_norm` | no | unset (no clipping); a number above 0 | Scales each update's gradients down to this norm when theirs is above it, as PyTorch's `clip_grad_norm_` does. MLX only: the PyTorch backends refuse it before anything launches. Recorded in the run BOM's optimizer when set. |
| `warmup_steps` | no | `min(100, steps/10)`; `0..steps` | Linear warmup duration. For runs longer than one step, the default is at least one. Explicit zero disables warmup. |
| `warmdown_steps` | no | half of the run for `warmup-stable-warmdown`, otherwise `0` | Linear warmdown duration. Warmup plus warmdown cannot exceed the run. |
| `minimum_learning_rate_ratio` | no | `0.1` for cosine, `0` for warmup-stable-warmdown; `0..1` | Final learning rate as a fraction of the peak. |
| `checkpoint_every` | no | `min(500, steps)`; `0..steps` | Checkpoint interval. Explicit zero disables periodic checkpoints. |
| `evaluate_every` | no | `min(500, steps)`; `0..steps` | Held-out evaluation interval. Explicit zero disables periodic evaluation; real backends still run safety and terminal artifact-quality evaluations whenever a held-out set exists. |
| `shuffle_buffer_records` | no | default `1024`; `1..1000000` | Maximum records retained by deterministic bounded shuffle. |
| `shuffle_buffer_bytes` | no | default 64 MiB; `1 B..16 GiB` | Maximum record text retained by deterministic bounded shuffle. |
| `corpus_weights` | only for `causal-pretrain-weighted`; legacy form | each weight `1..1000000` | Integer relative token exposure keyed by every selected corpus path. Configured corpus `weight` fields are preferred. |
| `evaluation_selection` | no | Profile default | `indexed-sample-v1` and `stratified-indexed-sample-v1` use bounded deterministic direct row reads and are the defaults. Legacy `lowest-sha256-v1` policies perform an exact full eligible-row scan. `contiguous-tail-v1` requires the shuffled profile and exactly one eligible text record; it trains on the leading portion and evaluates the trailing `evaluation_fraction`. |
| `evaluation_fraction` | no | default `0.01`; `0 <= value < 1` | Candidate fraction for deterministic held-out selection. |
| `evaluation_max_records` | no | default `256`; `0..1000000` | Held-out record cap. |
| `evaluation_max_bytes` | no | default 1 MiB; `0 B..16 GiB` | Held-out text-byte cap. |
| `evaluation_seed` | no | unsigned integer; default `seed` | Picks the held-out records instead of `seed`, so runs that shuffle differently hold out the same records and their held-out losses compare. |
| `artifact_selection` | no | `final`; default lowest held-out | Which weights the run publishes. By default, the checkpoint with the lowest held-out loss; `final`, the last step's weights, still verified against their held-out loss. |

WALDO versions before `evaluation_seed` and `artifact_selection` reject a
compose that declares either as an unknown field. They also can't read a model
trained with either: they report its run as not matching its model pin and
refuse to list the model store that holds it.

Exactly one of `tokens`, `epochs`, or legacy `steps` is normally declared. A
legacy compose may declare both `steps` and `epochs`; steps remains the exact
stop while epochs limits the finite source passes available to reach it.

For fixed-token and fixed-step stages, the planned token capacity is:

```text
derived_steps * batch_size * sequence_length
```

Records are continuously packed with an EOS token between records; document
boundaries do not force padding to a new sequence. Epoch-driven stages scan the
finite filtered stream and derive their exact steps before creating a run.
Fixed-token stages derive steps from the requested budget without scanning.
Their canonical Parquet rows are filtered, tokenized, and packed on demand,
with deterministic passes repeated until the worker receives the requested
number of optimizer steps.
Legacy stages declaring both fields verify that their epochs contain enough
packed targets to reach the requested steps. An impossible run fails during
preflight rather than after accelerator work begins or by silently shortening
its declared budget.

Setting any one of `evaluation_fraction`, `evaluation_max_records`, or
`evaluation_max_bytes` to zero disables the held-out set and resolves all
three values to zero.

The default indexed evaluation policies derive deterministic row positions
from the pinned shard record counts and seed (or `evaluation_seed`), then read only a bounded sample
of complete rows. License and content filters are applied to those candidates;
the selected identities and evaluation evidence are pinned before training.
There is no corpus-wide evaluation scan. The `stratified-` form distributes
candidates across logical corpus paths. The small selection artifact is
content-addressed under the model root and can be reused by later models and
token-budget variants.

The legacy `lowest-sha256-v1` and `stratified-lowest-sha256-v1` policies remain
available when an exact lowest-hash selection over every eligible row is
required. They scan all selected rows on first use and cache the result. They
should not be used accidentally for petabyte-scale training.

`contiguous-tail-v1` is the narrow single-stream control for corpora such as
Tiny Shakespeare. Its UTF-8 byte boundary, canonical row identity, held-out
byte count, and tokenizer targets are pinned in stage preflight. It does not
split the indexed record or add intermediate EOS boundaries. The held-out tail
must fit `evaluation_max_bytes`; WALDO fails rather than truncating it.

### Fixed profile behavior

All profiles default to AdamW with betas `0.9` and `0.95`, epsilon `1e-8`, and
a cosine schedule ending at 10% of the peak learning rate. A compose may select
the controlled Muon/AdamW or warmup-stable-warmdown experiments explicitly.
Continuous EOS packing remains a versioned profile fact.

A schema-1 compose has no fields for arbitrary chat-template expressions,
mixture-of-experts routing, or physical distributed topology. The optional built-in
interaction contract controls inference formatting; it does not change the
causal training objective. Hardware and backend topology remain machine-local
policy; other training behaviors require a separately versioned portable
contract rather than an ignored compose field.

| Profile | Training record order | Held-out selection | Corpus weights |
| --- | --- | --- | --- |
| `causal-pretrain-shuffled` | One bounded deterministic shuffle across the selection. | Deterministic bounded indexed sample across the selection. | Not accepted. |
| `causal-pretrain-balanced` | Balances emitted tokenizer targets equally across logical corpus paths, with bounded shuffle within each. | Deterministic bounded indexed sample stratified across corpus paths. | Not accepted. |
| `causal-pretrain-weighted` | Selects the corpus with the lowest emitted-target-to-declared-weight ratio, with bounded shuffle within each. | Deterministic bounded indexed sample stratified across corpus paths. | Required for every selected corpus. |

Each named profile currently has `profile_schema: 1` in the resolved run BOM.
That field versions the behavior contract independently; it is not a model
architecture version. The former `causal-pretrain-v1`, `-v2`, and `-v3` names
remain accepted as deprecated input aliases and resolve respectively to
`shuffled`, `balanced`, and `weighted`. New resolved run BOMs use the
behavior-named identities.

Use `causal-pretrain-balanced` when every selected corpus should receive equal
token exposure. Use `causal-pretrain-weighted` when the intended mixture is
unequal. Weights are relative—for example, `2` and `1` target approximately
twice as many emitted training tokens from the first corpus while it remains
available. They do not duplicate canonical records or alter corpus provenance.
Consequently, weights determine total mixture exposure for a fixed-token stage
that stops early; an epoch-driven stage still consumes every filtered record
from every selected corpus once per epoch, with weights affecting interleaving
rather than final totals.

## Common compose patterns

### Minimal model from scratch

```yaml
kind: waldo-model-compose
schema: 1
architecture:
  family: decoder-transformer
  context_tokens: 512
  vocabulary_size: 50259
  hidden_size: 512
  intermediate_size: 1536
  layers: 8
  attention_heads: 8
  key_value_heads: 2
  tie_embeddings: true
  parameter_dtype: bfloat16
  tokenizer:
    name: tiktoken/r50k_base
    revision: tiktoken-r50k-base
stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora: [core/books/gutenberg, science/plos]
    parameters:
      profile: causal-pretrain-balanced
      tokens: 1048576000
      batch_size: 64
      sequence_length: 512
      learning_rate: 0.0003
      seed: 42
```

### Initialize from managed weights

```yaml
base:
  model: conversation
```

Add this block to a complete compose whose architecture exactly matches
`conversation`. WALDO selects and pins its latest completed real checkpoint,
falling back to a verified pulled origin if no completed checkpoint exists.

To acquire the origin directly from a supported external source, pin its
immutable commit and omit `architecture` to inherit the verified definition:

```yaml
base:
  source: huggingface://organization/model@0123456789abcdef0123456789abcdef01234567
```

See [Base initialization](#base-initialization) for the complete source-based
compose, acquisition behavior, authentication, cache, provenance, and current
compatibility boundary.

### Multiple ordered stages

```yaml
stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora: [core/books/gutenberg, science/plos]
    parameters:
      profile: causal-pretrain-balanced
      tokens: 1048576000
      batch_size: 64
      sequence_length: 512
      learning_rate: 0.0003
      seed: 42

  - name: domain-tune
    type: fine-tuning
    objective: causal-language-modeling
    corpora: [core/common-pile/python-enhancement-proposals/peps]
    parameters:
      profile: causal-pretrain-shuffled
      epochs: 1
      batch_size: 32
      sequence_length: 512
      learning_rate: 0.00005
      seed: 43
```

The second stage starts from the first stage's completed weights. The
`fine-tuning` type is provenance; both stages currently use the causal
language-modeling objective.

## Validation and failure behavior

WALDO fails before training when a compose has:

- an unknown field, extra YAML document, unsupported kind, or schema;
- an unsupported architecture, tokenizer contract, dtype, or objective;
- zero architecture dimensions or incompatible attention-head divisibility;
- dropout outside `0..<1` or a sequence longer than the architecture context;
- no stages (unless `base.merge` makes the merged model the destination),
  duplicate stage names, no corpus selection, or duplicate corpora;
- invalid parameter ranges or an overflowing planned token capacity;
- corpus weights outside `causal-pretrain-weighted`, missing weighted-profile
  weights, or weights for unselected corpora;
- a base whose source is mutable or whose origin, architecture, or current weights do not match; or
- an existing destination model with a different immutable architecture.

During training, WALDO fails rather than accepting incomplete steps,
unaccounted corpus exposure, corrupt checkpoints, or artifacts that do not
match their recorded hashes.

## Portability and identity

Architecture, tokenizer, resolved profile, corpus BOMs, backend identity,
evaluation selection, checkpoints, telemetry, and output artifacts are
persisted in model and run records. Changing architecture fields creates a
different architecture identity. Changing stage parameters or corpus weights
creates a different run contract and prevents an incompatible checkpoint from
being resumed.

The compose remains portable because backend selection and hardware are not
part of it. Portability means WALDO can select any backend that implements the
declared architecture and objective; it does not promise that every compose
fits every machine. Run `waldo model forecast` before allocating substantial
compute.

Schema 1 is limited to WALDO's dense decoder architecture and current training
strategies. The planned contract for foundation adaptation, native imported
architectures, parameter-efficient tuning, stage lineages, and sparse-MoE
models is maintained in the
[Foundation, post-training, and sparse-MoE plan](FOUNDATION-MOE-PLAN.md). That
plan is not accepted schema-1 compose syntax.

See the measured examples in [`composes/`](../composes/), the broader
[model lifecycle](MODEL-LIFECYCLE.md), and the
[model export guide](MODEL-EXPORTS.md).
