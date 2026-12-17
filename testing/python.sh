#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)

. "$script_dir/interpreter.sh"
python=$(waldo_test_python_env) || exit 0

echo "testing: Python worker unit tests"
(cd "$repo_root" && "$python" -B -m unittest discover -s testing/python -p 'test_*.py' -v)
