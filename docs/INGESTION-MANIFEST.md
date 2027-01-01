# Ingestion manifest contract

This schema is the durable handoff for WALDO ingestion. It is not specific to
the OpenWALDO fetcher or to any acquisition implementation. The complete
workflow and trust boundaries are defined in [INGESTION.md](INGESTION.md).

A completed ingestion input is a manifest-backed corpus directory. WALDO
ingests it with an explicit index destination:

```sh
waldo index ingest /path/to/handoff core/example
```

The acquisition tool owns retrieval and shared source facts. WALDO owns format
detection, logical mapping, redaction, canonical Parquet, token/document
counts, lookaside publication, and index contribution generation. Acquisition
may be performed by an OpenWALDO fetcher, another tool, or a local preparation
process that implements this contract.

## One source

A single-source corpus places `manifest.json` and raw files in the same
directory. Raw files may be nested arbitrarily.

```text
handoff/
├── manifest.json
├── archive.jsonl.gz
└── nested/document.txt
```

The schema-1 manifest is:

```json
{
  "kind": "waldo-corpus-directory",
  "schema": 1,
  "corpus": {
    "id": "example",
    "title": "Example",
    "description": "Example training material."
  },
  "source": {
    "id": "example",
    "license": "CC-BY-4.0",
    "source": {
      "name": "Example upstream",
      "url": "https://example.org/data",
      "category": "public-dataset",
      "content": {
        "languages": ["en"],
        "programming_languages": ["Python"]
      },
      "license_evidence": {
        "declaration": "Creative Commons Attribution 4.0",
        "url": "https://example.org/license"
      }
    },
    "input": {"format": "text"}
  },
  "fetcher": {
    "name": "waldo-fetcher-1",
    "retrieved_at": "2026-08-19T00:00:00Z"
  },
  "raw": {
    "file_count": 2,
    "byte_count": 1234,
    "tree_sha256": "64-lowercase-hex-characters"
  }
}
```

The source ID may be omitted; WALDO then uses the corpus ID. `input.format` is
required even when the format has an automatic reader. `content.languages`
declares human languages using BCP 47 tags; use `mul` for known multilingual
material or `und` when unknown. Programming languages are declared separately
in `content.programming_languages`. These are corpus/source declarations, not
inferred per-record statistics.

The recursive raw tree and the logical records produced from it are separate
concepts. A directory may contain one file or thousands of files. WALDO hashes
every regular file as raw evidence, then the declared input adapter decides how
the tree maps to records. A text source-code tree may produce one record per
file; JSONL produces one record per line; a tree-aware adapter may combine a
root file and its dependencies into one record.

WALDO preserves the verified `input.format` declaration in the generated index
manifest as `sources[].input_formats`. This records the upstream physical input
format; canonical WALDO shards remain Parquet regardless of the source format.

## Multiple sources

Different sources or effective licenses use separate child directories. The
root manifest lists every allowed child explicitly:

```text
handoff/
├── manifest.json
├── source-one/
│   ├── manifest.json
│   └── records.jsonl.gz
└── source-two/
    ├── manifest.json
    └── messages.mbox.gz
```

Root manifest:

```json
{
  "kind": "waldo-corpus-directory",
  "schema": 1,
  "corpus": {
    "id": "example-suite",
    "title": "Example Suite",
    "description": "Two independently sourced collections."
  },
  "sources": ["source-one", "source-two"]
}
```

Each child manifest has this shape:

```json
{
  "kind": "waldo-source-directory",
  "schema": 1,
  "source": {
    "id": "source-one",
    "license": "CC0-1.0",
    "source": {
      "name": "Source one",
      "url": "https://example.org/one",
      "category": "public-dataset",
      "content": {"languages": ["en"]},
      "license_evidence": {"declaration": "CC0 1.0"}
    },
    "input": {
      "format": "jsonl",
      "type": "record-map",
      "fields": {"text": ["text"]}
    }
  },
  "fetcher": {"name": "waldo-fetcher-1"},
  "raw": {
    "file_count": 1,
    "byte_count": 100,
    "tree_sha256": "64-lowercase-hex-characters"
  }
}
```

The child directory name and source ID must match. Undeclared root entries,
symlinks, special files, and nested WALDO boundary manifests are rejected.
An ordinary raw file named `manifest.json`, such as a web application manifest,
remains source content and is included in raw-tree evidence.

## Raw-tree evidence

For every regular raw file, calculate its SHA-256 and byte count. Sort entries
by slash-separated relative path, then hash the UTF-8 inventory:

```text
FILE_SHA256<TAB>BYTES<TAB>RELATIVE_PATH<LF>
```

`file_count`, `byte_count`, and `tree_sha256` describe only raw files; the
boundary's `manifest.json` is excluded. WALDO independently probes each exact
file and rejects a mismatch.

## General input formats

The ingestion manifest declares the physical format, and WALDO independently
probes the bytes to verify that declaration:

| Format | Physical record |
| --- | --- |
| UTF-8 text or Markdown | one file |
| mbox, plain/gzip/zstd | one RFC 822 message |
| JSON | one top-level object, one top-level array of objects, or one object in the array at a declared `records` path |
| JSONL, plain/gzip/zstd | one object per nonblank line |
| Parquet | one row |
| XML | one file |
| PDF | one file, embedded text in page order |
| EPUB | one file, linear package spine in reading order |
| UTF-8 text (discovered LaTeX) | one root and its literal dependencies |

JSON/JSONL/Parquet mappings use `record-map`, `dialogue-pair`,
`chat-messages`, or `ranked-conversation-tree`. Whole-file text may use
`bounded-text` or `separated-text`; XML uses `xml-record`. Acquisition tools
retain general raw upstream formats and do not render corpus-specific
conversation templates.

A JSON record profile may declare `records` when upstream wraps its records
in an envelope object. The value is a dot-separated key path from the
top-level object to one array, such as `row` or `data.items`:

```json
{
  "format": "json",
  "type": "record-map",
  "records": "row",
  "fields": {"text": ["task"], "id": "task_id"}
}
```

Each array element becomes one record, and field paths resolve against that
element. WALDO streams the elements without loading the envelope, so the
mapped-record bound applies to each element rather than to the file. The JSON
decoder still materializes individual scalar tokens, including skipped strings,
so peak memory is bounded by the largest record element or scalar token. Values
outside the array are validated but not mapped. WALDO rejects a top-level
array, a missing, duplicated, or non-object path key, a target that is not a
non-empty array of objects, and malformed or additional top-level JSON.

`separated-text` preserves one upstream text artifact while interpreting a
literal delimiter as the logical record boundary. For example:

```json
{
  "format": "text",
  "type": "separated-text",
  "separator": "<|endoftext|>",
  "on_empty": "skip"
}
```

Each non-empty segment becomes one canonical record with a distinct source
identity. The adapter trims boundary whitespace and appends one newline; it
does not rewrite the retained source artifact.

PDF and EPUB are built-in document adapters and do not require a logical
profile type:

```json
{"format":"pdf"}
```

```json
{"format":"epub"}
```

Each file becomes one canonical document. PDF ingestion supports text-layer
PDF 1.0 through 1.7 and rejects encrypted, malformed, PDF 2.x, image-only, and
scanned documents; OCR is not implicit. EPUB ingestion verifies the ZIP/OCF structure,
follows the package spine, skips navigation and `linear="no"` resources, and
extracts supported local XHTML, HTML, or SVG text. It rejects unsafe paths,
external references, unusable spine resources, encrypted content entries, and
containers exceeding bounded expansion limits. Embedded document metadata is
preserved as redacted row metadata. The source manifest remains authoritative
for the effective license; EPUB rights declarations are retained as raw
metadata and never silently interpreted as a normalized license.

`chat-messages` accepts a `messages.role_aliases` object when upstream speaker
labels differ from WALDO's canonical `system`, `user`, `assistant`, and `tool`
roles. Alias matching is case-insensitive. For example, a task-dialogue corpus
where `SYSTEM` denotes the responding assistant declares:

```json
{
  "format": "json",
  "type": "chat-messages",
  "messages": {
    "role": "turns[].speaker",
    "content": "turns[].utterance",
    "role_aliases": {
      "USER": "user",
      "SYSTEM": "assistant"
    }
  }
}
```

Text must be NUL-free UTF-8. Archives that WALDO does not read directly must be
safely unpacked by acquisition. Empty files are not trainable records. WALDO
pins file identity before conversion and rejects files that change afterward.
Every non-empty file must be accounted for by the selected adapter as a
logical input, a dependency of a logical input, or an explicitly supported
non-content resource. Structured JSON, JSONL, Parquet, and XML must carry the
required logical input mapping. WALDO fails before conversion on unsupported,
ambiguous, unclaimed, or unmapped files; it does not silently convert raw
markup to text or binary bytes to base64 training records.

### LaTeX projects

WALDO automatically discovers `.tex` members at any depth in the verified
raw tree of an ordinary text source (`{"format":"text"}`). No LaTeX
selector, root field, mapping or format override is used. Other text
files keep their normal file boundaries. Each independent root emits one
document. A dependency shared by two roots is an error.

The adapter reads at most 4,096 nonempty, uncompressed UTF-8 `.tex` files
and 16 MiB per source. It validates each complete project even when a
fragment such as `42` would probe as another format on its own.

For example, a book with the following two files emits one document.

```tex
% book.tex
\documentclass{book}
\begin{document}
\chapter{Rates}
\input{chapters/curve}
\end{document}
```

```tex
% chapters/curve.tex
The slope is $2x$.
```

Each root needs a document environment. Literal braced `\input`, `\include`
and `\subfile` paths resolve relative to the including file within the same
source. The `.tex` suffix is optional. A wrapped subfile may use
`\documentclass[../book.tex]{subfiles}`. Includes in the preamble, duplicate
ownership, missing or unused files, cycles and trees deeper than 64 files
are rejected.

Supported classes are article, book and report. The optional class size is
10pt, 11pt or 12pt. Packages amsmath, amssymb and subfiles may be declared
one per command. WALDO removes comments and simple styling, separates
headings and paragraphs with a blank line and preserves supported math with
its delimiters. Examples include `$x^2$`, `\[a+b=c\]` and equation environments.
Declaring a package does not extend the command set. Supported math control
words are `frac`, `sqrt`, `sum`, `prod`, `int`, `lim`, `infty`, `to`, `alpha`,
`beta`, `gamma`, `delta`, `pi`, `theta`, `lambda`, `times`, `cdot`, `pm`, `leq`,
`geq`, `neq` and `approx`.
The parser rejects unknown commands, user macros, figures, tables and external
resources. It does not check mathematical correctness or typeset the input.

The row metadata includes the format, relative root and number of member
files. The row source identifies the complete project under
[ADR 0096](adr/0096-manifest-latex-projects.md).

### Canonical processing

Before hashing, deduplication, measurement, and packing, WALDO applies its
pinned privacy-redaction policy. Canonical shard and manifest statistics—not
the handoff manifest—are authoritative for retained documents and tokens.

During ingestion, the verified raw `file_count` and `byte_count` provide the
known progress totals. WALDO reports completed files/bytes plus live retained
document and token counts as canonical batches are processed. Exact final
counts are persisted in the generated index manifest; ingestion manifests
never guess token or retained-document totals.

The earlier `waldo-source-directory` root containing a `raw/` directory remains
readable for compatibility. New ingestion inputs must use the corpus-directory
layout above.
