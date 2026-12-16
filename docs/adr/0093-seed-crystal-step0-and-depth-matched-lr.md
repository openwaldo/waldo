# ADR 0093: Depth-matched residual learning rates, Seed Crystal Step-0 initialization, and spectral-rank telemetry

Status: accepted

## Context

WALDO's reference composes (`0001` through `0008`, spanning `9` to `32` layers)
declare `architecture.initialization: depth-scaled`, which initializes residual
output projections (`attention.o_proj` and `feed_forward.down`) with standard
deviation `0.02 / sqrt(2L)`. However, both the PyTorch/TorchTitan worker
(`internal/training/workers/pytorch.py`) and the MLX worker
(`internal/training/workers/mlx.py`) passed all model parameters to `AdamW`
under a single flat scalar learning rate.

Because `AdamW` normalizes updates by the element-wise second moment `sqrt(v_t)`,
each coordinate update has magnitude `O(lr)` independent of initial parameter
RMS `sigma_0`. Scaling `sigma_0` down by `1 / sqrt(2L)` without scaling `lr`
by the same factor inflates the relative per-step displacement
`||Delta W||_F / ||W_0||_F` on residual output projections by `sqrt(2L)`
(`5.66x` at `L=16`, `8.00x` at `L=32`). Controlled Dense and Sparse-MoE
ablations (Seed Crystal Stage P1 v2, 36 runs on public FineWeb-Edu and
WikiText-103 at `L=16`, archived at
`https://huggingface.co/datasets/OpenFlowLabs/seed-crystal-benchmark`) verified
that unmatched `depth-scaled` + flat `AdamW` hits `5.51x` (Dense) / `5.67x`
(MoE) displacement and collapses `o_proj` energy-entropy spectral rank by
`-72%` (`0.103 / 0.100` vs. `0.367 / 0.355` when residual learning rates are
depth-matched).

Those same controlled experiments showed that matching residual-output learning
rates (`lr_out = lr / sqrt(2L)`) cures the collapse and improves validation
loss by `-0.214 nats` (Dense) and `-0.212` to `-0.222 nats` (MoE) over flat
Gaussian, while initializing transformer weights on Haar-uniform Stiefel
isometric frames (`stiefel-depth-scaled`) and orthogonalizing SwiGLU `up` vs.
`gate` rows plus symmetric Lowdin MoE expert decorrelation (`axial-crystal`)
preserves `+20.8%` to `+22.0%` higher `o_proj` spectral rank and `+14.9%` to
`+18.8%` higher `q_proj` rank after `1,000` high-LR WSD steps at zero per-step
training overhead.

## Decision

1. **Depth-matched residual output learning-rate scaling (`residual_lr_scale`):**
   - Training parameters accept an optional `residual_lr_scale` field with
     values `depth-matched` (`lr_out = lr / sqrt(2L)` on residual output
     projections `o_proj`, `feed_forward.down`, `down_proj`, `experts_down`) or
     `none` (explicit flat learning rate across all parameters).
   - When `residual_lr_scale` is omitted, both `pytorch.py` (including
     TorchTitan) and `mlx.py` automatically apply `1 / sqrt(2L)` whenever
     `architecture.initialization` is `depth-scaled`, `stiefel-depth-scaled`,
     or `axial-crystal`, and retain `1.0` for `normal` initialization.
   - `ResolvedParameters.Optimizer.ResidualLRScale` records any explicit compose
     choice with `omitempty`, keeping existing `normal` run BOMs unchanged.

2. **Additive Step-0 spectral initialization modes (`architecture.initialization`):**
   - Extend `architecture.initialization` with two additive, deterministic,
     zero-external-dependency modes alongside `normal` and `depth-scaled`:
     - `stiefel-depth-scaled`: Haar-uniform semi-orthogonal QR frames (Mezzadri
       sign normalization) scaled to exact WALDO RMS (`0.02` base,
       `0.02 / sqrt(2L)` on residual outputs).
     - `axial-crystal`: `stiefel-depth-scaled` plus row-wise SwiGLU
       `up perpendicular to gate` Gram-Schmidt projection and symmetric Lowdin
       `G^{-1/2} X` decorrelation across 3D MoE expert parameter banks when
       present.

3. **Optional `o_proj` effective spectral-rank telemetry:**
   - Extend `training.Event` with optional `o_proj_effective_rank` and
     `training.Observation` with optional `step0_o_proj_effective_rank` and
     `final_o_proj_effective_rank`, validated to be finite and in `(0, 1]`.
   - Workers compute energy-entropy effective rank
     `exp(H(s^2 / sum(s^2))) / min(m, n)` only at Step 0, evaluation
     checkpoints, and final export on the primary rank so training throughput
     is unaffected.

## Consequences

- Existing composes using `initialization: depth-scaled` automatically avoid
  the `sqrt(2L)` AdamW rank-collapse trap while allowing explicit opt-out via
  `residual_lr_scale: none` for controlled ablations or legacy reproduction.
- Existing `initialization: normal` composes and persisted run BOMs are
  unaffected.
- Operators can adopt `stiefel-depth-scaled` or `axial-crystal` without
  changing checkpoint formats, inference runtimes, or per-step compute cost.
- Spectral conditioning regressions become auditable through run observations
  and evaluation metrics rather than silent weight degradation.
