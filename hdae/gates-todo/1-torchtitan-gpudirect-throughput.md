# Gate 1: TorchTitan GPUDirect throughput

## Goal

Improve the next multi-host 1B TorchTitan run without changing the global optimizer batch, training
sequence membership, checkpoint semantics, or model math.

## Scope

- Default an explicitly configured RDMA TorchTitan topology to DMA-BUF GPUDirect RDMA at the NCCL
  `SYS` distance, with an explicit machine-local override.
- Propagate that setting to every host.
- Report the transport NCCL actually selected and warn when RDMA is host staged.
- Change only the next reference 1B compose from accumulation 2 to accumulation 1; leave historical
  experimental composes unchanged.
- Restart throughput accounting after an exact prepared-cache checkpoint seek.
- Keep `torch.compile` disabled by default.

## Exclusions

- No live-run mutation or profiling.
- No model, corpus, optimizer, precision, or global-batch change.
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

## Verification

Status: technically passed, pending human acceptance.

Delivery: https://github.com/openwaldo/waldo/pull/51

- `go test ./internal/config ./internal/training`
- focused `internal/cli` NCCL configuration and hostfile propagation tests
- `python3 -m py_compile` for the worker and throughput/conformance scripts
- `WALDO_TEST_CPU_ONLY=1 ./testing/all.sh`
- bounded four-H200 results recorded above; no live training process was modified or profiled
