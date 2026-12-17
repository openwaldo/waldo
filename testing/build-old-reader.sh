#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
# Run inside the build container with Go and git available. The local clone
# keeps both the old source and binary outside the working repository.
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: $0 /absolute/path/outside/repository/waldo-c07ed8a" >&2
    exit 2
fi
repository=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
case "$1" in /*) ;; *) echo "output must be absolute" >&2; exit 2 ;; esac
mkdir -p "$(dirname -- "$1")"
output=$(CDPATH='' cd -- "$(dirname -- "$1")" && pwd)/$(basename -- "$1")
case "$output" in "$repository"/*) echo "output must be outside the repository" >&2; exit 2 ;; esac
revision=c07ed8a41c144474a67f252952fe3dd32c672f89
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
git clone --quiet --shared --no-checkout "$repository" "$work/source"
git -C "$work/source" checkout --quiet --detach "$revision"
(cd "$work/source" && go build -buildvcs=true -o "$output" ./cmd/waldo)
echo "Built $revision: $output"
echo "Run tests with WALDO_OLD_BINARY=$output"
