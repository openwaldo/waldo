# Training throughput qualification

WALDO includes a fixed-input DDP benchmark for measuring training changes
without reading a corpus or modifying a model run:

```console
torchrun --standalone --nproc-per-node=4 \
  testing/python/pytorch_throughput_benchmark.py \
  --model-source internal/pytorchruntime/model.py
```

The default workload is the 1.034B-parameter, 2048-token rung architecture
with global batch 8. It runs the same synthetic global batches through these
variants:

1. the legacy accumulation-2 path;
2. accumulation 1, which gives each of four ranks two sequences per microbatch;
3. accumulation 2 with DDP `no_sync()` on the first microbatch;
4. one loss/token collective at the optimizer boundary;
5. foreach gradient processing and AdamW;
6. fused CUDA AdamW; and
7. compiled accumulation-1 execution.

Each JSON result reports optimizer-step duration, tokens/sec, achieved
TFLOP/sec, and forward, backward, scalar-communication, gradient-processing,
and optimizer time. DDP gradient communication remains nested in backward.
The benchmark intentionally does not install a custom DDP communication hook:
doing so changes the reducer path being qualified and can alter gradient
accumulation under `no_sync()`. Input creation and host-to-device transfer are
outside the timed region.

Every variant begins from identical weights and consumes identical sequences.
The legacy path is run twice before any optimization. That repeated-legacy
control measures the full-size BF16 workload's own nondeterminism. Optimized
weights must remain within the larger of the nominal absolute tolerance
(`2e-5`, or `2e-4` for a different microbatch shape or compiled execution) and
125% of the observed repeated-legacy maximum error. The control and effective
tolerance are printed in every comparison. This prevents the gate from
rejecting an optimization for noise that also occurs when the unchanged path
is repeated; it is not permission to exceed the measured control envelope.

For a quick wiring check, add `--tiny --sequence-length 128`. Benchmark results
must be recorded from the intended GPU topology; GPU utilization alone is not
evidence of an improvement. `torch.compile` remains opt-in and must not be
enabled for a compose until its loss, gradients, updates, checkpoint reload,
and deterministic generation satisfy the repository conformance gates.

The benchmark also accepts `--bucket-cap-mb`, `--gradient-reduce-dtype`, and
`--global-batch` for controlled communication experiments. `--throughput-only`
skips the expensive full-state numerical comparison and must not be used as
correctness evidence. A changed global batch is a weak-scaling experiment with
different optimizer semantics; it is not comparable to fixed-global-batch
strong scaling.

## Four-H200 qualification

The Gate 1 qualification used fixed synthetic batches at sequence length 2048,
global batch 8, and the 1.034B-parameter architecture on four H200 NVL GPUs
across two hosts. The hosts used a 400 Gb/s InfiniBand link.

| Change | Tokens/sec |
| --- | ---: |
| Legacy synchronization, accumulation 2 | 16.200K |
| Foreach/no-sync path, accumulation 2, NCCL `GDR 0` | 28.093K |
| Accumulation 1, NCCL `GDR 0` | 29.453K |
| Foreach/no-sync path, accumulation 2, NCCL `GDR 1` | 41.568K |
| Accumulation 1, NCCL `GDR 1` | 44.553K |
| Accumulation 1, `GDR 1`, 100 MiB buckets | 69.888K |
| Accumulation 1, `GDR 1`, 128 MiB buckets, at least 8 channels | 72.510K |

The accumulation-1 update stayed within the calibrated BF16 comparison
tolerance. The compiled candidate did not, so compilation remains disabled in
the reference compose. These are qualification measurements for that topology,
not general performance promises.

The follow-up scaling qualification found that raw four-rank NCCL all-reduce
reached about 330 Gbit/s, so the fabric was not the bottleneck. The 1.034B model
has about 3.85 GiB of FP32 gradients. PyTorch's 25 MiB DDP default therefore
issued roughly 160 reductions per optimizer update; measured 25 MiB
all-reduces took 1.57 ms each. Raising the multi-node DDP bucket to 128 MiB
reduced that launch/ordering cost by grouping the gradient into roughly thirty
reductions. Eight NCCL channels added a smaller measured gain; sixteen channels
and BF16 compression were both slower and were rejected.

With the selected defaults, the fixed-global-batch comparison was 72.653K
tokens/sec on two H200s and 72.510K on four H200s. This is 99.8%
throughput retention, eliminating the backward-scaling regression. It is not a
2x speedup because global batch 8 leaves each four-rank worker only two
sequences: saved forward/backward compute is offset by the unavoidable
cross-node FP32 all-reduce. An explicitly labeled four-GPU global-batch-16
control, which restores four sequences per rank but changes optimizer
semantics, reached 107.528K tokens/sec.
