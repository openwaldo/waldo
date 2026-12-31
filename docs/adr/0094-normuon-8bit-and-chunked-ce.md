# ADR 0094: Add 8-bit NorMuon optimizer and zero-dependency chunked cross-entropy

Status: accepted

## Context

Pretraining mid-sized models (`150M` to `600M` parameters) with modern
`50K` to `100K` subword vocabularies on commodity single GPUs (`16 GiB` to
`24 GiB` VRAM, such as NVIDIA T4/L4 or consumer workstations) hits two memory
and convergence bottlenecks in WALDO's PyTorch worker:

1. **Optimizer memory and orthogonalization quality:** `muon-adamw` stores full
   FP32 momentum buffers and uses fixed 5-step Newton-Schulz coefficients
   `(3.4445, -4.7750, 2.0315)` with aspect scaling `sqrt(max(1, m/n))` rather
   than matching AdamW's `~0.2` update RMS (`0.2 * sqrt(max(m, n))`). It also
   lacks row equilibration, per-neuron variance normalization, cautious weight
   decay, and 3D batched MoE expert support.
2. **Full-logit cross-entropy VRAM spikes:** `Trainer.train_batch` and
   `Trainer.evaluate_model` materialize full `[B, T, V]` float32 logits before
   calling `F.cross_entropy`. At `batch_size = 4`, `sequence_length = 2048`,
   and `vocabulary_size = 65536` (`100259` for `cl100k_base`), the float32
   logits tensor plus backward buffers alone consume `5.5 GiB` to `8.5 GiB`
   of peak VRAM. Third-party fused Triton cross-entropy libraries add heavy
   binary/compiler dependencies and can regress throughput on Ada/Turing GPUs
   at small hidden widths (`d <= 1024`).

Controlled ablations and multi-wave pretraining runs on NVIDIA L4 (`24 GiB`)
demonstrated both fixes with zero extra Python dependencies:

- **Stage C0 (`13`-arm L4 scout suite, `150M` dense + `600M` MoE):**
  `normuon-8bit-adamw` (Polar Express `arXiv:2505.16932` + MuonEq
  `arXiv:2603.28254` + Muon+ `arXiv:2602.21545` + NorMuon factored variance
  `arXiv:2510.05491` + Moonlight `0.2 * sqrt(max(m, n))` `arXiv:2502.16982` +
  Cautious Weight Decay + blockwise linear `int8` momentum `block_size = 128`
  with FP32 scales `arXiv:2509.23106v3`) matched full FP32 NorMuon within
  `+0.0011 BPB` (`0.5517` vs `0.5506`) while cutting hidden-matrix momentum
  state by `~73%` (`~62%` total optimizer state reduction) and sustaining
  `20.73M tokens/CU` at `5.26 GiB` VRAM.
- **Stage C1.1 (`350M` dense, `65K` vocab, `2048` seq, `297.80M` tokens /
  `4,544` steps across 3 L4 waves):** Pure PyTorch checkpointed chunked
  cross-entropy (`cross_entropy_chunk_tokens = 1024`) lowered peak VRAM by
  `-5.52 GiB` (`18.92 GiB -> 13.40 GiB`) while preserving the masked objective
  (`0.000000` FP32 parity in unit tests; note that floating-point reduction
  rounding can still introduce small loss/gradient differences across chunk
  boundaries, especially in mixed precision). Validation BPB improved monotonically across all 3 waves
  (`val_neutral 0.78488 -> 0.64942`, `val_code 0.55612 -> 0.44977`,
  `val_tools 0.43911 -> 0.32794`), and live inspection of all `138` 8-bit
  momentum buffers at `step 4,544` confirmed zero dead-zone collapse
  (`zero_frac` `0.008` to `0.031`, mean `0.010`).

## Decision

1. **Additive `normuon-adamw` and `normuon-8bit-adamw` optimizer recipes:**
   - Extend `training.Parameters.Optimizer` in `internal/training/profile.go`
     to accept `normuon-adamw` and `normuon-8bit-adamw` alongside `adamw` and
     `muon-adamw`.
   - Implement `NorMuonAdamW` in `internal/training/workers/pytorch.py`
     combining Polar Express 5-step orthogonalization, MuonEq row
     equilibration, Muon+ Frobenius norm snapping, NorMuon per-neuron variance
     reduction, Moonlight `0.2 * sqrt(max(m, n))` scaling, Cautious Weight
     Decay, and optional blockwise linear `int8` momentum (`block_size = 128`,
     FP32 scales).
   - Route all hidden 2D linear and 3D batched expert matrices to NorMuon and
     embeddings, untied output heads, routers, conv1d weights, and 0D/1D
     parameters to AdamW, verified at startup by fail-closed
     `assert_no_hidden_adamw(model, optimizer)`.
   - Keep `adamw` and `muon-adamw` completely unchanged. Like `muon-adamw`,
     distributed runs with `normuon-*` require `data-parallel` placement until
     sharded Muon is implemented; MLX continues to fail closed on non-`adamw`
     optimizers.
   - Store all `NorMuonAdamW` optimizer state exclusively as plain PyTorch
     tensors (`int8` quantized momentum, `float32` block scales, `float32`
     factored second moment) so checkpoint save and `torch.load(...,
     weights_only=True)` resume remain exact and self-contained.

2. **Optional zero-dependency chunked cross-entropy (`cross_entropy_chunk_tokens`):**
   - Add optional `cross_entropy_chunk_tokens` (`0..65536`, default `0` /
     disabled, JSON/YAML `omitempty`) to `training.Parameters` and
     `training.ResolvedParameters`.
   - Refactor `DecoderLM` in `internal/pytorchruntime/model.py` (and the
     fallback worker copy) into `forward_hidden`, `output_head`, and
     `chunked_cross_entropy_sum`, invoked through `DecoderLM.forward(tokens,
     targets=..., mask=..., cross_entropy_chunk_tokens=...)` so `DDP`
     (including `no_sync()` and `static_graph`), `FSDP`, and `torch.compile`
     observe the complete forward and backward graph without bypassing wrapper
     hooks.
   - Use `torch.utils.checkpoint.checkpoint(..., use_reentrant=False,
     preserve_rng_state=False)` per token chunk during training and direct
     chunked accumulation during `torch.no_grad()` evaluation so both training
     and held-out artifact verification avoid full `[B, T, V]` logit spikes.
   - Fail closed in `internal/training/workers/mlx.py` if a compose requests
     `cross_entropy_chunk_tokens > 0`.

## Consequences

- Existing Schema-1 composes, run BOMs, checkpoints, and `adamw`/`muon-adamw`
  training trajectories remain bit-for-bit unchanged when the new fields are
  omitted.
- PyTorch and TorchTitan users gain `~62%` smaller optimizer state and multi-GB
  activation-memory savings on large vocabularies with zero third-party kernel
  dependencies.
- Both features compose cleanly with ADR 0092 (Sparse-MoE 3D expert tensors)
  and ADR 0093 (Seed Crystal initialization and depth-matched residual learning
  rates).
