# ADR 0091: Size multi-node DDP buckets for large FP32 gradients

Status: accepted
- Date: 2026-12-01

## Context

A controlled 1.034B-parameter benchmark with global batch 8 reached 72.653K
tokens/sec on two local H200s but only 44.554K on four H200s across two nodes.
NCCL confirmed DMA-BUF GPUDirect RDMA and a standalone all-reduce reached about
330 Gbit/s on the 400 Gbit/s fabric. Forward time scaled down; backward time
including DDP synchronization grew from 135.6 ms to 302.5 ms.

WALDO retains FP32 gradients, master weights, and optimizer state. The model's
gradient is therefore about 3.85 GiB. PyTorch's 25 MiB DDP default divides it
into roughly 160 reductions per update. The measured four-rank 25 MiB
all-reduce took 1.57 ms, making collective launch and ordering—not fabric
bandwidth—the dominant cost.

## Decision

Multi-node TorchTitan data parallelism uses 128 MiB DDP buckets. Single-node
execution retains PyTorch's 25 MiB behavior. HCA-configured multi-node launches
request at least eight NCCL channels and remove inherited minimum/maximum
channel settings so every host receives the same policy.

Startup reports the DDP bucket size and requested NCCL channel policy. FP32
gradient, weight, optimizer, checkpoint, and accumulation semantics are
unchanged. BF16 gradient compression is not enabled because the measured cast
overhead made it slower. Sixteen channels were also slower than the selected
configuration.

## Consequences

On the reference four-H200 topology, accumulation-1 throughput improved from
44.554K to 72.510K tokens/sec. The default two-H200 result was 72.653K, so
fixed-global-batch throughput retention is 99.8% and the backward scaling
regression is eliminated.

This does not promise linear strong scaling. At global batch 8, four ranks
process only two sequences each and the saved compute is offset by the required
cross-node all-reduce. An explicitly separate global-batch-16 control reached
107.528K tokens/sec, but that changes optimizer semantics and is not enabled
automatically.

The TorchTitan worker revision changes. Interrupted checkpoints remain bound to
their original backend revision; portable completed weights are unaffected.
