# Gate 1: TorchTitan GPUDirect throughput

## Goal

Make multi-host 1B TorchTitan scaling useful and explainable: four H200s across two Reno nodes must
retain at least 98% of two-H200 throughput for the same fixed-global-batch synthetic workload, while
checkpoint, sequence-membership, and durable model semantics remain correct.

## Scope

- Default an explicitly configured RDMA TorchTitan topology to DMA-BUF GPUDirect RDMA at the NCCL
  `SYS` distance, with an explicit machine-local override.
- Propagate that setting to every host.
- Report the transport NCCL actually selected and warn when RDMA is host staged.
- Change only the next reference 1B compose from accumulation 2 to accumulation 1; leave historical
  experimental composes unchanged.
- Restart throughput accounting after an exact prepared-cache checkpoint seek.
- Keep `torch.compile` disabled by default.
- Isolate backward compute from DDP gradient communication and measure one-node versus two-node
  scaling with byte-identical benchmark and model sources.
- Evaluate bucket geometry, NCCL channel/algorithm selection, and reduced-precision gradient
  communication independently. Any changed gradient representation must retain FP32 master weights
  and optimizer state and pass explicit numerical and checkpoint conformance.
- Carry only a demonstrated correction into the production worker and reference compose.

## Exclusions

- No live-run mutation or profiling.
- No corpus, optimizer, or checkpoint-format change.
- No silent global-batch change merely to make a throughput number larger; weak-scaling batch
  experiments must be labeled separately from the fixed-global-batch acceptance workload.
- No automatic PR merge.

## Acceptance criteria

1. An HCA-configured multi-host TorchTitan run defaults to `NCCL_DMABUF_ENABLE=1` and
   `NCCL_NET_GDR_LEVEL=SYS`.
2. `model.nccl.gdr-level` supports `auto`, `loc`, `pix`, `pxb`, `phb`, and `sys`; invalid values fail
   before launch. `auto` delegates distance selection to NCCL.
3. Runs without an HCA continue to disable InfiniBand/RDMA and do not force a GDR level.
4. Hostfile launches pass the resolved GDR setting to every secondary node.
5. Startup output distinguishes confirmed GPUDirect RDMA from host-staged RDMA.
6. `composes/0008-general-base-1b/compose.yaml` preserves global batch 8 while using accumulation 1.
7. Exact prepared-cache resume starts a new telemetry rate window before new training work.
8. Focused tests and `./testing/all.sh` pass.
9. A signed commit is delivered in a PR; this gate remains pending until human acceptance.
10. The controlled two-H200 and four-H200 benchmarks use the same 1.034B architecture, 2048-token
    context, global batch 8, BF16 compute, fixed synthetic sequences, and byte-identical sources.
11. The corrected four-H200 fixed-global-batch path retains at least 98% of the two-H200 path;
    phase timings identify forward, backward/gradient communication, gradient processing, and
    optimizer cost, and NCCL diagnostics confirm the selected transport.
12. Any reduced-precision communication candidate records loss, gradient/update error, save/reload
    equivalence, deterministic sequence membership, and checkpoint compatibility before it can be
    enabled.

## Bounded benchmark evidence

Fixed synthetic batches, sequence length 2048, global batch 8, four H200 NVL GPUs across two hosts:

| Configuration | Tokens/sec |
| --- | ---: |
| Existing synchronization, accumulation 2 | 16.200K |
| Current foreach/no-sync path, accumulation 2, host-staged RDMA | 28.093K |
| Accumulation 1, host-staged RDMA | 29.453K |
| Current path, accumulation 2, confirmed GDRDMA | 41.568K |
| Accumulation 1, confirmed GDRDMA | 44.553K |

NCCL identified the original cross-host path as `NET/IB` with `GDR 0`. With DMA-BUF and a `SYS`
distance allowance it identified `NET/IB/GDRDMA` with `GDR 1`. The accumulation-1 update matched the
reference within the calibrated BF16 tolerance. A `torch.compile` candidate exceeded that tolerance
and is rejected by this gate.

## Review checkpoint

Passing automated evidence does not close this gate. Open the PR and stop for human review.

## Remediation evidence

Human review rejected the initial result on 2026-12-01 because the multi-host configuration scaled
backwards. Five warmup and ten measured optimizer steps reproduced:

| Configuration | Accumulation | Tokens/sec | Step seconds | Forward | Backward including DDP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 H200s, one node | 2 | 60.411K | 0.2712 | 0.0687 | 0.1702 |
| 4 H200s, two nodes | 2 | 25.882K | 0.6330 | 0.0451 | 0.5548 |
| 2 H200s, one node | 1 | 72.653K | 0.2255 | 0.0588 | 0.1356 |
| 4 H200s, two nodes | 1 | 44.554K | 0.3677 | 0.0341 | 0.3025 |

The four-rank run confirmed `NET/IB/GDRDMA` and `GDR 1`. Forward compute improved with four GPUs,
while backward plus DDP synchronization regressed by 166.9 ms. The active diagnosis is therefore
FP32 gradient synchronization and DDP/NCCL collective geometry, not corpus delivery or host-staged
RDMA. Both nodes were idle before and after the bounded benchmark.

Raw four-rank all-reduce reached 329.9-333.7 Gbit/s for 256-512 MiB payloads. A 25 MiB payload took
1.57 ms. The 1.034B model's roughly 3.85 GiB FP32 gradient therefore became about 160 collectives
under PyTorch's 25 MiB default. The qualified fix uses 128 MiB DDP buckets on multi-node runs and
requests at least eight NCCL channels on configured RDMA launches:

| Four-H200 candidate | Tokens/sec | Step seconds | Backward including DDP | Decision |
| --- | ---: | ---: | ---: | --- |
| 25 MiB, NCCL default channels | 44.554K | 0.3677 | 0.3025 | reject |
| 25 MiB, minimum 8 channels | 48.392K | 0.3386 | 0.2734 | reject |
| 100 MiB, NCCL default channels | 69.888K | 0.2344 | 0.1695 | viable |
| 100 MiB, minimum 8 channels | 72.041K | 0.2274 | 0.1624 | viable |
| 128 MiB, minimum 8 channels | 72.510K | 0.2260 | 0.1608 | select |
| 100 MiB, minimum 16 channels | 72.276K | 0.2267 | 0.1614 | reject; no gain |
| 100 MiB, minimum 8 channels, BF16 reduction | 68.305K | 0.2399 | 0.1740 | reject; cast overhead |

The selected one-node default retains 25 MiB buckets and reaches 72.653K tokens/sec. The selected
four-GPU result retains 99.8% of that throughput and satisfies the fixed-global-batch retention
criterion. A separately labeled global-batch-16 control reached 107.528K tokens/sec; it is not used
for acceptance or enabled automatically because it changes optimizer semantics.

Two-rank deterministic conformance measured maximum weight error `1.862645149230957e-09` between
25 MiB and 128 MiB buckets, inside the `2e-6` absolute and `2e-5` relative tolerances. Sequence
coverage remained exact and checkpoint-reload logits remained exact. No reduced-precision
communication is carried into the worker.

## Verification

Status: remediation technically passed; pending renewed human acceptance.

Delivery: https://github.com/openwaldo/waldo/pull/51

- `go test ./internal/config ./internal/training`
- focused `internal/cli` NCCL configuration and hostfile propagation tests
- `python3 -m py_compile` for the worker and throughput/conformance scripts
- `WALDO_TEST_CPU_ONLY=1 ./testing/all.sh`
- bounded four-H200 results recorded above; no live training process was modified or profiled
