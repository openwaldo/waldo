#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
# Source from a test entry point. Pure shell: it never needs Go.
#
# Native scripts (PyTorch, TorchTitan, MLX, worker harnesses) select exactly as
# they did on upstream/main: $WALDO_PYTHON, python3, then python, and only need
# a runnable interpreter plus whatever the script itself checks.
# Entry points that build Python environments (waldo_test_python_env) also
# require Python >= 3.11 with pip, venv and ensurepip.

# Print the existing native candidates, one path per line, in selection order.
# Arguments are extra candidates tried after the chain (for example MLX paths).
waldo_test_python_candidates() {
    seen=""
    for name in "${WALDO_APPLICATION_PYTHON:-}" "${WALDO_PYTHON:-}" python3 python "$@"; do
        [ -n "$name" ] || continue
        path=$(command -v "$name" 2>/dev/null) || continue
        [ -x "$path" ] || continue
        case "
$seen
" in *"
$path
"*) continue ;; esac
        seen="$seen
$path"
        printf '%s\n' "$path"
    done
}

# Print the first native candidate for which the given Python code exits 0.
# With no code, print the first candidate. Returns 1 when none qualifies.
waldo_test_python_with() {
    code=${1:-}
    shift 2>/dev/null || true
    candidates=$(waldo_test_python_candidates "$@")
    old_ifs=$IFS
    IFS='
'
    for candidate in $candidates; do
        IFS=$old_ifs
        if [ -z "$code" ] || "$candidate" -c "$code" >/dev/null 2>&1; then
            printf '%s\n' "$candidate"
            return 0
        fi
        IFS='
'
    done
    IFS=$old_ifs
    return 1
}

# First native candidate, or a clear skip reason and status 1.
waldo_test_python() {
    if waldo_test_python_with ""; then
        return 0
    fi
    echo "testing: Python skipped: no python3 or python on PATH (WALDO_PYTHON unset or unusable)" >&2
    return 1
}

# Interpreter for entry points that build environments. An explicit override
# (WALDO_APPLICATION_PYTHON, else WALDO_PYTHON) never falls back when unsuitable.
waldo_test_python_env() {
    if [ -n "${WALDO_TEST_PYTHON_HELPER:-}" ]; then
        "$WALDO_TEST_PYTHON_HELPER"
        return
    fi
    probe='import sys
if sys.version_info < (3, 11):
    raise SystemExit("Python >= 3.11 required; found " + sys.version.split()[0])
import pip, venv, ensurepip
print(".".join(map(str, sys.version_info[:3])))'
    override=${WALDO_APPLICATION_PYTHON:-${WALDO_PYTHON:-}}
    if [ -n "$override" ]; then
        set -- "$override"
    else
        set -- python3 python3.14 python3.13 python3.12 python3.11 python
    fi
    reasons=""
    for name in "$@"; do
        path=$(command -v "$name" 2>/dev/null) || { reasons="$reasons $name: unavailable;"; continue; }
        if version=$("$path" -I -B -c "$probe" 2>&1); then
            echo "testing: Python $version ($path)" >&2
            printf '%s\n' "$path"
            return 0
        fi
        reasons="$reasons $name: ${version##*
};"
    done
    echo "testing: Python skipped: Python >= 3.11 with pip, venv and ensurepip unavailable ($reasons )" >&2
    return 1
}
