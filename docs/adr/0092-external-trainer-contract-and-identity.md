# ADR 0092: Pin external trainers as model identity

Status: accepted
- Implementation: single-process trainer lifecycle and tokenizer apps; distributed launch planned.

## Context

WALDO's built-in architecture cannot express every causal language model.
A supplied trainer must not become a second owner of corpus selection or hide
the program and environment that define the resulting model.

## Decision

- A compose selects external applications through optional top-level `trainer`
  and `tokenizer` blocks; old strict readers refuse these blocks. Stages retain
  native data, budget, seed, evaluation, selection, conversation and slice fields.
- Each stage places trainer settings in `parameters.external_trainer_parameters`,
  a nested map validated against the selected trainer's schema. WALDO validates
  shared data/lifecycle fields and checks resolved batch/stream consistency;
  the nested map cannot override those fields. External stages reject built-in
  optimizer settings at the outer level with guidance to move them into the map,
  and never apply built-in optimizer validation or defaults. Without a trainer,
  the map is rejected and existing parameter validation/defaults are unchanged.
- `waldo-trainer.yaml` declares kind, schema, name, protocol, module or script
  entrypoint, commands, launch profiles, objectives, output, schema-file paths,
  and named `python-lock` environments. Capabilities have this one owner.
  Static JSON Schemas for architecture and trainer parameters permit validation
  without code execution.
- NDJSON `resolve` fills defaults and returns each stage's complete trainer
  parameter map, batch decomposition, frameworks, devices and driver/CUDA evidence.
  A second single-process resolve must preserve the trainer-parameter hash.
  `train` exchanges begin, events and complete; `evaluate` scores supplied weights
  at step zero for evaluate-only.
  Errors are protocol frames; built-in worker protocols remain unchanged.
- Portable identity pins trainer and optional tokenizer repository, full commit,
  tree, path and manifest hash; selected environment name, lock hash and Python
  version; schema bytes, architecture, resolved trainer parameters and corpus BOMs.
  Launch profile, launcher, world shape and host facts belong only in run BOMs.
- WALDO owns selection, ordering, held-out split, slices, balancing, exact step
  budgets, packing, loss masks and resume position. Trainers receive token IDs,
  never the index or Parquet. Objectives remain causal-language-modeling and
  assistant-response-modeling; this does not add training methods.
- Optional `waldo-tokenizer.yaml` supplies a long-lived NDJSON `serve` codec;
  otherwise WALDO uses its native tokenizer. Vocabulary and special-token facts
  are static manifest fields; handshake runtime versions are run evidence.
  The configuration schema document and hash travel in the plan for offline checks.
  It shares the trainer environment
  by default; a separate lock is allowed. Assets are hash-pinned, not vendored.
- Resume is required: WALDO writes and verifies checkpoint manifests and seeks
  the stream. Pickle is confined to private verified checkpoints loaded with
  `weights_only=True`. Same-trainer, same-architecture external `base` uses the
  stage weight handoff and native parent pin; other bases, merge and join refuse.

## Consequences

- Interrupted/uninterrupted conformance is mandatory; byte-identical claims
  apply only to tested configurations. Built-in contracts are not relaxed.
- Source URLs reject credentials; environment reuse independently verifies
  trusted contents and rejects unverified bytecode.
- Builds on [0017](0017-portable-training-backend-contract.md),
  [0018](0018-training-profile-and-worker-protocol.md), [0029](0029-resumable-training-checkpoints.md),
  [0030](0030-deterministic-heldout-evaluation.md), [0046](0046-portable-subword-tokenization.md),
  [0059](0059-token-and-epoch-training-budgets.md) and [0060](0060-structured-conversation-training-views.md).
