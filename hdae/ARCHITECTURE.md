# Architecture

The change keeps model and training semantics unchanged. It adjusts only machine-local TorchTitan
transport policy, one future compose's microbatch shape, transport observability, and resumed-rate
accounting.

- Machine policy remains in `internal/config` and is propagated by the multi-host launcher.
- TorchTitan maps that policy to NCCL environment variables.
- The worker reports the transport NCCL actually selected, not merely the requested transport.
- The immutable compose continues to own global batch size and gradient accumulation.
- Existing checkpoints, model BOMs, corpus order, and numerical training semantics are not rewritten.

