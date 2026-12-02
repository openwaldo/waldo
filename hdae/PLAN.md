# Plan

1. Persist Gate 1 and its measured baseline.
2. Add a configurable, safe GPUDirect RDMA default for multi-host TorchTitan.
3. Report whether NCCL actually selected GPU-direct or host-staged RDMA.
4. Use accumulation 1 in the next 1B reference compose without changing its global batch.
5. Correct throughput windows after exact checkpoint seeks.
6. Run focused tests and the complete repository suite.
7. Open a PR and stop for human acceptance.
8. After rejected acceptance, reproduce one-node versus two-node scaling with identical fixed inputs.
9. Isolate gradient communication, test bounded transport and representation hypotheses, and retain
   only a correctness-qualified fix.
10. Re-run conformance and update PR 51 for a second human checkpoint.
11. Selected remediation: 128 MiB multi-node DDP buckets and at least eight NCCL channels; reject
    BF16 reduction and sixteen channels based on bounded measurements.
