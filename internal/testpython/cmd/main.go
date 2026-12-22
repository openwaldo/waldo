// Copyright (c) 2026 OpenWALDO Project contributors
// SPDX-License-Identifier: Apache-2.0
package main

import (
	"fmt"
	"github.com/openwaldo/waldo/internal/testpython"
	"os"
)

func main() {
	override := os.Getenv("WALDO_APPLICATION_PYTHON")
	if override == "" {
		override = os.Getenv("WALDO_PYTHON")
	}
	python, err := testpython.Find(override)
	if err != nil {
		fmt.Fprintln(os.Stderr, "testing: Python skipped:", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "testing: Python %s (%s)\n", python.Version, python.Path)
	fmt.Println(python.Path)
}
