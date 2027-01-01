# ADR 0096: Plan a LaTeX project as one document

Status: accepted

## Context

A chapter file can be part of a book. Converting every file independently
would train on that chapter twice and could give it a different source
identity from the book.

## Decision

The existing planner discovers `.tex` members anywhere in a verified text
source. The manifest declares neither a LaTeX adapter nor a root. The
built-in `latex-text-v1` adapter derives roots from literal dependencies.
Each supported file belongs to exactly one document. Shared dependencies,
cycles, unclaimed files and unsupported TeX features are errors. See the
[manifest contract](../INGESTION-MANIFEST.md) for the accepted subset.

Planning binds each member to its source-relative root. Plan and progress
retain the individual raw artifacts. Conversion rechecks the pinned bytes,
expands literal includes in memory and emits one canonical text row per root.
No TeX engine runs. The manifest continues to own source and license facts.

The row source hashes the adapter version, root name and ordered pairs of
relative path and file digest, using the existing length-prefixed identity
encoding. The content hash still describes extracted text. This preserves
the distinction between a changed input and duplicate canonical content.

## Compatibility

The new plan field is omitted for every existing adapter. Older readers
can treat individual `.tex` files as plain text. Regenerate those plans
to use project discovery. Index, shard and record schemas stay unchanged. Changes to the extraction rules that alter
canonical text require a new adapter identity.
