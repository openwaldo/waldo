#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
set -eu
if [ "${WALDO_E2E_EXTERNAL_QWEN3:-0}" != 1 ]; then
    echo 'testing: Qwen3 CLI qualification skipped (set WALDO_E2E_EXTERNAL_QWEN3=1)'
    exit 0
fi
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/../.." && pwd)
. "$repo_root/testing/interpreter.sh"
# Cross-compiled internal/testpython/cmd permits the same discovery on hosts
# without Go. It is the shared helper, not another interpreter selection policy.
if [ -n "${WALDO_TEST_PYTHON_HELPER:-}" ]; then
    python=$("$WALDO_TEST_PYTHON_HELPER") || exit 0
else
    python=$(waldo_test_python) || exit 0
fi
export WALDO_APPLICATION_PYTHON="$python"
exec "$python" -B "$repo_root/testing/python/external_qwen3_e2e.py" "$@"
