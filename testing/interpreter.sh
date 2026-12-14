#!/bin/sh
# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
# Source after setting repo_root. The Go helper is shared with Go fixtures.
waldo_test_python() {
    (cd "$repo_root" && go run ./internal/testpython/cmd)
}
