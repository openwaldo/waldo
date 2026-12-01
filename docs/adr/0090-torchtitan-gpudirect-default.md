# ADR 0090: Default explicit TorchTitan RDMA to verified GPUDirect

Status: accepted
- Date: 2026-12-01

## Context

An HCA-configured four-H200 TorchTitan benchmark used NCCL InfiniBand transport
but reported `GDR 0`, so inter-node GPU traffic was staged through host memory.
The GPUs and HCA were NUMA-local but separated by PCIe host bridges. Allowing
the NCCL `SYS` topology distance with DMA-BUF changed the selected path to
`NET/IB/GDRDMA` and `GDR 1`, increasing the bounded production-like benchmark
from 28.093K to 41.568K tokens/sec at accumulation 2. Accumulation 1 reached
44.553K tokens/sec while preserving global batch 8 and matching the reference
update within the calibrated BF16 tolerance.

Configuration alone is not proof that NCCL selected GPUDirect RDMA. Startup
must distinguish requested policy from observed transport.

## Decision

When a multi-host TorchTitan run explicitly configures an HCA, WALDO enables
DMA-BUF and defaults `NCCL_NET_GDR_LEVEL` to `SYS`. The machine-local
`model.nccl.gdr-level` setting may delegate to NCCL with `auto` or select
`loc`, `pix`, `pxb`, `phb`, or `sys`. The launcher passes the resolved value to
every host.

WALDO captures NCCL initialization diagnostics outside durable model artifacts,
reports whether every rank selected GPUDirect RDMA, and removes those temporary
diagnostics after the worker exits. Runs without an HCA continue to disable the
RDMA transport.

The next reference 1B compose uses accumulation 1 because its global batch fits
across four GPUs. Historical experimental composes retain their recorded
settings. `torch.compile` remains disabled because the measured candidate did
not satisfy the numerical-equivalence gate.

## Consequences

The default favors direct GPU-to-HCA transfer on explicitly selected RDMA
topologies, including systems whose devices are separated by host bridges.
Operators can narrow the distance or delegate it to NCCL. Startup output now
states actual transport rather than treating an HCA selection as proof of
GPUDirect.

The worker revision changes, so interrupted checkpoints created by the previous
revision must be resumed with the matching previous binary. Complete weight
artifacts remain portable.
