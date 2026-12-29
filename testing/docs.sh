#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)

echo "testing: documentation"

grep_status=0
grep -rnE --include='*.md' \
    'waldo index update|--rebuild-shards|waldo index ingest .*recipe\.ya?ml|--replace' \
    "$repo_root/README.md" "$repo_root/AGENTS.md" "$repo_root/docs" \
    || grep_status=$?
case "$grep_status" in
    0)
        echo "obsolete command or flag found in maintained documentation" >&2
        exit 1
        ;;
    1)
        ;;
    *)
        echo "obsolete command search failed with exit status $grep_status" >&2
        exit 1
        ;;
esac

for target in \
    docs/README.md \
    docs/INGESTION.md \
    docs/INGESTION-MANIFEST.md \
    docs/INGESTION-DESIGN.md \
    docs/MODEL-COMPOSE.md \
    docs/MODEL-LIFECYCLE.md \
    docs/MODEL-EXPORTS.md \
    docs/COMPATIBILITY.md \
    docs/TESTING.md
do
    test -f "$repo_root/$target" || {
        echo "required documentation is missing: $target" >&2
        exit 1
    }
done

adr_index="$repo_root/docs/adr/README.md"
for adr in "$repo_root"/docs/adr/[0-9][0-9][0-9][0-9]-*.md
do
    grep -qx 'Status: accepted' "$adr" || {
        echo "ADR does not have exactly accepted status: $adr" >&2
        exit 1
    }
    name=$(basename "$adr")
    grep -Fq "($name)" "$adr_index" || {
        echo "ADR is missing from docs/adr/README.md: $name" >&2
        exit 1
    }
done
