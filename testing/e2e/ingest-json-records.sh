#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
temporary_base=${TMPDIR:-/tmp}
work=$(mktemp -d "$temporary_base/waldo-json-records-e2e.XXXXXX")

cleanup() {
  if [ "${WALDO_E2E_KEEP:-0}" = "1" ]; then
    echo "preserved JSON records E2E workspace: $work"
    return
  fi
  case "$work" in
    "$temporary_base"/waldo-json-records-e2e.*) rm -rf -- "$work" ;;
    *) echo "refusing to remove unexpected workspace: $work" >&2 ;;
  esac
}
trap cleanup EXIT HUP INT TERM

binary="$work/waldo"
index_root="$work/waldo-index"
handoff="$work/handoff"
export_root="$work/export"
export WALDO_CONFIG="$work/config.json"
rows=1000

echo "testing: JSON records streamed from an array inside a top-level object"
(cd "$repo_root" && GOCACHE="$work/go-cache" go build -o "$binary" ./cmd/waldo)
mkdir -p "$handoff"

# An envelope larger than the probe window, with the records array between
# other values that must be skipped rather than mapped.
{
  printf '{"table_id":"tasks","column":[{"column_id":"code"},{"column_id":"task"}],"row":['
  row=1
  while [ "$row" -le "$rows" ]; do
    [ "$row" -eq 1 ] || printf ','
    printf '{"code":"%06d","task":"Task %d describes a distinct occupational activity for envelope streaming.","rating":%d.5}' "$row" "$row" "$row"
    row=$((row + 1))
  done
  printf '],"trailer":{"generated":"fixture","notes":["not","records"]}}\n'
} > "$handoff/tasks.json"

file_bytes=$(wc -c < "$handoff/tasks.json" | tr -d ' ')
if command -v sha256sum >/dev/null 2>&1; then
  file_sha=$(sha256sum "$handoff/tasks.json" | awk '{print $1}')
  tree_sha=$(printf '%s\t%s\t%s\n' "$file_sha" "$file_bytes" tasks.json | sha256sum | awk '{print $1}')
else
  file_sha=$(shasum -a 256 "$handoff/tasks.json" | awk '{print $1}')
  tree_sha=$(printf '%s\t%s\t%s\n' "$file_sha" "$file_bytes" tasks.json | shasum -a 256 | awk '{print $1}')
fi

cat > "$handoff/manifest.json" <<EOF
{
  "kind": "waldo-corpus-directory",
  "schema": 1,
  "corpus": {"id": "json-records", "title": "JSON records E2E", "description": "Disposable enveloped JSON fixture."},
  "source": {
    "id": "json-records",
    "license": "CC0-1.0",
    "source": {
      "name": "json-records-e2e",
      "url": "https://example.invalid/json-records",
      "category": "public-dataset",
      "content": {"languages": ["en"]},
      "license_evidence": {"declaration": "CC0 1.0"}
    },
    "input": {"format": "json", "type": "record-map", "records": "row", "fields": {"text": ["task"], "id": "code", "meta": {"rating": "rating"}}}
  },
  "fetcher": {"name": "json-records-e2e", "retrieved_at": "2026-12-09T00:00:00Z"},
  "raw": {"file_count": 1, "byte_count": $file_bytes, "tree_sha256": "$tree_sha"}
}
EOF

"$binary" index init "$index_root"
"$binary" config set index "$index_root"
"$binary" config set lookaside "file://$work/lookaside"
"$binary" config set lookaside.cache "$work/cache"
"$binary" config set lookaside.cache.max-size 64MiB
"$binary" config set lookaside.scratch "$work/scratch"
"$binary" config set ingest.staging "$work/staging"

destination="$index_root/core/e2e/json-records"
"$binary" index ingest "$handoff" "$destination" --dry-run
"$binary" index ingest "$handoff" "$destination"

contribution=""
for candidate in "$work"/staging/*/contribution; do
  [ -d "$candidate" ] || continue
  [ -z "$contribution" ] || { echo "multiple contribution overlays found" >&2; exit 1; }
  contribution=$candidate
done
[ -n "$contribution" ] || { echo "contribution overlay not found" >&2; exit 1; }
cp -R "$contribution"/. "$index_root"/

"$binary" index verify core/e2e/json-records --objects
"$binary" index export core/e2e/json-records "$export_root" --format jsonl

records="$work/records.jsonl"
find "$export_root/data" -type f -name '*.jsonl' -exec cat {} + > "$records"
exported=$(wc -l < "$records" | tr -d ' ')
[ "$exported" -eq "$rows" ] || {
  echo "exported $exported records; want one per array element ($rows)" >&2
  exit 1
}
grep -q '"source":"000500"' "$records" || {
  echo "mapped record ID was not preserved as the source" >&2
  exit 1
}
if grep -Eq 'table_id|trailer|generated' "$records"; then
  echo "envelope values leaked into records" >&2
  exit 1
fi

echo "E2E JSON records passed: $rows array elements ingested as $exported records"
