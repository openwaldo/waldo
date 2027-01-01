# 0092: Stream JSON records from an array at a declared path

Status: accepted

## Context

ADR 0061 streams a top-level JSON array one element at a time, but a top-level
object is decoded whole and becomes one record. Some general upstream exports
wrap their records in an envelope object, for example
`{"table_id": ..., "column": [...], "row": [...]}`. Such a file becomes one
oversized record that exceeds the mapped-record bound and costs several times
its size in memory, and one record per envelope is not a useful training unit.
Raising the record bound or converting the file during acquisition would
violate the bounded-memory and retained-raw-format rules.

## Decision

A record profile for the `json` container may declare `records`, a
dot-separated key path from the top-level object to one array. Each element of
that array is decoded, mapped, and bounded as one record, exactly like an
element of a top-level array. Field paths resolve against the element.

WALDO walks tokens to the declared array and skips other values without
retaining complete skipped containers. The JSON decoder still materializes
individual scalar tokens, including skipped strings. Ingestion fails when the top-level value is not an object, a
path key is absent or duplicated, an intermediate value is not an object, the
target is not a non-empty array, an element is not an object, or the file
contains malformed or additional top-level JSON. Values outside the array are
validated but not mapped.

`records` is a general mapping and never recognizes a particular corpus. It is
omitted when unset, so existing profiles, plans, and adapter identities are
unchanged.

## Consequences

- Enveloped JSON exports can be retained as published and ingested with
  memory bounded by the largest record element or scalar token rather than the
  whole file.
- Fetcher validation applies the same path and samples elements, not the
  envelope.
- WALDO versions without this field reject such manifests as unknown input.
- Mapping envelope values onto each record is not supported; a future
  decision may add it.

Amends [0061](0061-stream-json-record-arrays.md) and
[0034](0034-declarative-ingest-profiles.md).
