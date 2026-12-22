# ADR 0093: Keep external training in native lifecycle records

Status: accepted
- Implementation: records, single-process verification, and external export/import.

## Context

External models need the same lineage, training closure and release checks
as models trained by built-in backends. Their architecture-specific weights
require validation and export without WALDO's built-in tensor converters.

## Decision

- Extend the native schema-1 plan, run and model records. Preserve native
  `corpus_bom_sha256`/`corpus_bom`, `initialization`, `parent`, and
  `run_bom`/`bom_sha256` meanings. These records also own the trainer-specific
  facts needed to validate external models and follow their provenance. Plans
  and run BOMs retain the resolved `parameters.external_trainer_parameters` map
  and its identity pin; inspection validates it using the pinned trainer schema,
  independently of built-in optimizer validation. Exact schema documents travel
  in the plan alongside their hashes for offline validation.
- External plan, model and run kinds are `waldo-external-model-plan`,
  `waldo-external-model` and `waldo-external-training-run`; model and run BOMs
  use `openwaldo-external-bom` with their native subjects. Readers dispatch
  before architecture decoding and hashing. Old readers must refuse these
  records; fixtures must prove refusal, including exported provenance reads.
  The pinned `c07ed8a` reader refuses even Llama-compatible Hugging Face
  releases: decoding drops external fields, so exported run-BOM hashes differ.
  The binary fixture proves this boundary; no additional release marker is used.
- WALDO checks rooted paths, sizes and hashes, monotonic progress, finite
  metrics, consumption against sent tokens, exact held-out counts, and
  loss/bits-per-byte against NLL sums. It parses Safetensors headers and scans
  tensors for NaN/Inf. The consumption ledger lives outside trainer-writable
  HOME. Promotion gates and best/final artifact selection are unchanged.
- Manifest `output: safetensors` is the default: weights and opaque JSON
  configuration, without a loader promise. `output: huggingface` additionally
  promises a causal-LM directory for an architecture Transformers knows.
  Completion requires `config.json` with a non-empty string `model_type` and
  `tokenizer.json`, with remote-code hooks refused. Go does not validate a
  Transformers architecture list; loading is proven only by the reference
  trainer E2E. Export retains its file checks as defense in depth.
- `model export --format waldo` uses ExportPackage for either output profile.
  Publication includes only verified Safetensors weights, JSON configuration
  and tokenizer assets, plus WALDO's provenance and release metadata; private
  checkpoint files never ship. Native exports keep their existing behavior.
- `--format huggingface` requires the huggingface output profile, copies
  verified files without tensor conversion, and writes the native schema-1
  model-release envelope, LINEAGE.json, provenance-*.json and TRAINING-CLOSURE.json.
  Attribution, EU-BOM and signing retain native semantics.
- External packages retain the immutable PLAN.json, MODEL.json and full native
  run records for inspection on import. Hugging Face places current public
  artifacts at the root; MODEL-BOM.json retains their managed paths so import
  restores them without tensor normalization or changing plan identity. Other
  historical public artifacts retain their paths; recovery files are omitted.
  A local import name is a directory alias, not a new immutable model name.
- Reject `auto_map`, `trust_remote_code`, `custom_pipelines`, `_auto_class`,
  `_attn_implementation`, `_attn_implementation_internal`, `attn_implementation`,
  `_experts_implementation`, `_experts_implementation_internal`,
  `experts_implementation` and `quantization_config` in configuration/tokenizer
  JSON, including nested keys; publish unquantized weights without remote code.
  mlx, gguf and ollama exports refuse external models before conversion.

## Consequences

- Lineage, closure, pull checks and model gate share native traversal after
  external-aware decoding; opaque architecture validation needs explicit work.
- Checks detect faulty trainers, not malicious code running as the operator.
  Hashes do not prove honest computation or create a process sandbox.
- Builds on [0084](0084-record-model-lineage.md), [0087](0087-import-exported-packages-from-a-directory.md),
  [0089](0089-publish-training-provenance-across-lineage.md), [0044](0044-verify-persisted-training-artifacts.md),
  [0075](0075-immutable-evaluation-and-contamination-gates.md) and [0079](0079-publish-best-heldout-checkpoint.md).
