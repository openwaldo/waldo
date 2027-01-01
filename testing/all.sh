#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

set -eu

if [ "${WALDO_TEST_CPU_ONLY:-0}" = "1" ]; then
    export CUDA_VISIBLE_DEVICES=""
fi

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

"$script_dir/unit.sh"
"$script_dir/vet.sh"
"$script_dir/docs.sh"
"$script_dir/python.sh"
WALDO_CONFORMANCE_REQUIRED=0 "$script_dir/training-conformance.sh"
"$script_dir/e2e/ingest-direct.sh"
"$script_dir/e2e/ingest-json-records.sh"
"$script_dir/e2e/structured-conversation.sh"
"$script_dir/e2e/model-fake.sh"
if [ "${WALDO_TEST_CPU_ONLY:-0}" = "1" ]; then
    echo "testing: accelerator lifecycle tests intentionally skipped (WALDO_TEST_CPU_ONLY=1)"
    exit 0
fi
"$script_dir/e2e/model-mlx.sh"
"$script_dir/e2e/model-pytorch.sh"
"$script_dir/e2e/model-pytorch-memorization.sh"
"$script_dir/e2e/model-torchtitan.sh"
"$script_dir/e2e/model-torchtitan-multinode.sh"
