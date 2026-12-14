#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)
. "$script_dir/interpreter.sh"
python=$(waldo_test_python) || exit 0
exec "$python" "$script_dir/python/pytorch_precision_resume.py" "$@"
