# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0
# The bootstrap Go toolchain selects the version required by go.mod.
FROM golang:1.25 AS go
FROM python:3.9-slim
COPY --from=go /usr/local/go /usr/local/go
ENV PATH="/usr/local/go/bin:${PATH}" GOTOOLCHAIN=auto
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev openssh-client && rm -rf /var/lib/apt/lists/*
