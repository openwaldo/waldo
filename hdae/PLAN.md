# Plan

1. Persist Gate 1 and its measured baseline.
2. Add a configurable, safe GPUDirect RDMA default for multi-host TorchTitan.
3. Report whether NCCL actually selected GPU-direct or host-staged RDMA.
4. Use accumulation 1 in the next 1B reference compose without changing its global batch.
5. Correct throughput windows after exact checkpoint seeks.
6. Run focused tests and the complete repository suite.
7. Open a PR and stop for human acceptance.

