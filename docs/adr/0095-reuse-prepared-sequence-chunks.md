# ADR 0095: Reuse verified prepared chunks across learning-rate changes

Status: accepted

## Context

The node-local cache in [ADR 0078](0078-cache-versioned-prepared-sequence-chunks.md)
binds a prepared stream to a particular Run BOM and every resolved parameter.
Changing the learning rate alone changes that binding even though it leaves
the packed tokens, masks and sequence ownership unchanged.

## Decision

Keep the exact run key and schema-3 manifest. On an exact miss, look up a
second key that clears only the Run BOM digest and base learning rate from
the original key. Include the ordered input pins, excluding machine-local
filenames, and the pre-tokenization mode. Node rank selects a separate entry
within each key.

After committing a new compact cache, atomically publish a schema-1
`openwaldo-prepared-payload` reference at
`by-payload/<payload SHA-256>/node-<rank>.json`. It records the payload
digest, source Run BOM digest, learning rate and source manifest digest.
Reconstruct the source run key from the target preparation inputs and the
source BOM digest and rate. Validate the source manifest, including its
identity, Run BOM binding, topology and digest. Enforce the target byte limit.

Hard-link the chunks into a private directory and check the size and SHA-256
of every linked chunk, including any prefix before a checkpoint. Write a
separate manifest with the target identity and Run BOM digest and publish
the directory by atomic rename. Neither Run BOM nor the original manifest
changes. A nonblocking lock serializes writers for a given payload and node.
Contending trainers can stream their inputs while the writer finishes.

## Consequences

- First reuse by another run reads the entire payload for verification. Later
  retries use the target manifest independently and retain indexed seeking.
  Each consumed compact chunk is hashed before its first frame is sent.
- Existing caches without a reference stay readable by the original run.
  Only newly indexed schema-3 caches are eligible for cross-run reuse.
- Missing references, unsupported hard links and insufficient cache budgets
  retain deterministic preparation. Integrity mismatches fail closed.
- A cold launch still builds the cache concurrently with training. Worker
  frames, checkpoints and the public CLI are unchanged.
