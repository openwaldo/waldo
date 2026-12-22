# ADR 0093: Mark a run BOM that records newer optimizer settings

Status: accepted
- Date: 2026-12-22

## Context

A run BOM (`RUN-BOM.json`) is pinned by its hash in the run record and the
model. A waldo reads it into its own types and hashes it again, so a field it
doesn't know drops out and the hash no longer matches. `bias_correction` and
`max_grad_norm` are new optimizer settings in a compose's training parameters
(docs/MODEL-COMPOSE.md), and a run BOM that records either can't be re-hashed
by a waldo from before them. Such a waldo fails it as a run that doesn't match
its model pin, which reads as tampering rather than as a newer format.

## Decision

- A run BOM is schema 2 when its optimizer records `bias_correction` or
  `max_grad_norm`, and schema 1 otherwise, byte for byte as before. Both
  settings are omitted when unset.
- `Inspect` refuses a run BOM of a schema it doesn't know, naming the schema,
  so a waldo from here on says a later format is newer rather than broken.
- A schema-1 run BOM that records either setting, as commits before this
  decision on the same branch wrote, is still read: its hash pins its bytes,
  and nothing reads the schema to decide what a setting means.

## Consequences

- Runs that use neither setting write and read exactly as before.
- A waldo from before this can't inspect, compose from, export or pull a model
  with a schema-2 run BOM, and says only that its run doesn't match its pin.
- Pulled and submitted run BOMs (provenance files) are checked by hash, not
  by schema.
