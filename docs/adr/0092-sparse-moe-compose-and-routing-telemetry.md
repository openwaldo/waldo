# ADR 0092: Represent sparse-MoE architectures, active-parameter forecasts, and routing telemetry

Status: accepted

## Context

`docs/FOUNDATION-MOE-PLAN.md` defines WALDO's target Sparse-MoE model contract,
noting that dense parameter counts are inadequate for forecasting storage,
compute, and training health on mixture-of-experts architectures. Schema-1 model
composes, `forecast.fitness`, and worker observations previously represented
dense decoders only.

Without a portable MoE declaration in the model compose and structured routing
observations in the worker protocol:

- `waldo model forecast` overstates compute FLOPs when given total parameters
  or understates weight, checkpoint, and optimizer memory when given active
  parameters;
- training runs cannot detect single-layer or last-layer expert collapse,
  router saturation, or token dropping through WALDO's standard observation
  pipeline; and
- empirical 3-seed Iso-FLOP Sparse-MoE ablations (Seed Crystal Stage P1 v2,
  168.51M MoE on public FineWeb-Edu/WikiText-103, archived at
  `https://huggingface.co/datasets/OpenFlowLabs/seed-crystal-benchmark`) showed
  that running MoE without auxiliary-loss-free load-balance bias allows a single
  seed's last-layer normalized router entropy `H_norm` to dip to `0.527`
  (`max_share = 0.605`) even while other seeds remain well balanced
  (`0.915`–`0.916`) and aggregate validation loss looks healthy.

## Decision

WALDO adds a portable, optional `architecture.moe` block to model composes,
makes parameter accounting and compute/memory forecasting MoE-aware, and extends
worker events and terminal observations with validated routing health telemetry.

### 1. Portable `architecture.moe` compose contract

When `architecture.moe` is omitted, compose validation, forecasting, fitness
analysis, and execution remain bit-for-bit identical to existing dense decoder
composes. When present, `architecture.moe` declares:

```yaml
architecture:
  family: decoder-transformer
  # ... existing dense dimensions ...
  moe:
    first_k_dense_replace: 1        # leading dense FFN layers before MoE begins
    num_experts: 16                 # routed experts per MoE layer (>= 2)
    experts_per_tok: 2              # top-k active routed experts per token
    moe_intermediate_size: 1024     # per-expert FFN inner width
    shared_experts: 1               # always-active shared experts (0 allowed)
    shared_expert_intermediate_size: 1024
    shared_expert_gate: false       # optional learned gate over shared-expert output (Qwen-style); requires shared_experts > 0
    router_activation: sigmoid      # softmax | sigmoid
    router_renorm: true             # renormalize selected top-k weights
    router_use_bias: true           # auxiliary-loss-free load-balance bias
    router_aux_loss_coef: 0.0       # 0.0 when using bias-only balancing
    router_z_loss_coef: 0.001       # optional router logit stability penalty
    capacity_factor: 0.0            # 0.0 = dropless token routing
```

Machine-local parallelism (expert parallel degree, all-to-all dispatch strategy,
kernel fusion, and device placement) remains execution policy outside the
portable compose (consistent with ADR 0017 and ADR 0020).

### 2. MoE-aware parameter accounting and forecasting

`waldo model forecast` and `forecast.fitness` decompose every MoE compose into
three distinct counts:

- `total_parameters` (`approximate_parameters`): embedding, attention, norms,
  leading dense FFN layers, router weights, shared experts, and all routed
  experts — drives weight, FP32 master weight, optimizer, and checkpoint memory
  estimates;
- `active_parameters_per_token`: embedding, attention, norms, leading dense FFN
  layers, router weights, shared experts, and `(experts_per_tok / num_experts)`
  of routed experts — drives conventional `6 * N_active * D` and
  architecture-aware compute FLOPs; and
- `trainable_parameters`: distinguishes full-parameter training from future
  adapter-only fine-tuning or frozen-trunk specialization.

### 3. First-class MoE routing health telemetry

Worker progress/evaluation events and terminal run observations accept an
optional `routing` (`RoutingTelemetry`) object carrying validated metrics.
All routing metrics are defined strictly over **routed experts**
(`num_experts`) and MUST exclude always-active `shared_experts` (which bypass
the router and are accounted for separately in `shared_expert_parameters` and
`active_parameters_per_token`), so shared-expert activity cannot mask dead
routed experts or skew utilization and entropy:

- `expert_utilization`: fraction of routed experts receiving non-zero tokens
  (`0..1`, excluding shared experts);
- `router_entropy`: mean normalized routing entropy `H_norm` across MoE layers
  computed over routed experts only (`0..1`);
- `min_layer_router_entropy`: minimum per-layer `H_norm` (`0..1`, `<= router_entropy`),
  catching single-layer / last-layer collapse masked by layer averages;
- `load_balance_cv`: coefficient of variation of token counts across routed
  experts (`>= 0`);
- `router_aux_loss`: optional auxiliary load-balancing loss (`>= 0`); and
- `dropped_token_fraction`: fraction of routed tokens dropped (`0..1`, `0.0` for
  dropless runs).

### 4. Planned incremental execution roadmap (not yet implemented in this PR)

This ADR lands the control-plane compose schema, MoE-aware forecasting, and
validated routing telemetry first. Built-in execution and small-GPU
collaborative pretraining capabilities (such as the open Kvasir v3 Cognitive
Core RFC at `https://huggingface.co/OpenFlowLabs/kvasir-v3-cognitive-core`)
follow in clean incremental PRs:

- **Planned W3 (Built-In Dropless Sparse-MoE Runtime & Export):** Implement
  dropless fine-grained Sparse-MoE blocks (FP32 router weights and
  auxiliary-loss-free bias updates) in `internal/pytorchruntime/model.py` and
  `internal/training/workers/pytorch.py` (with TorchTitan support) plus BF16
  SafeTensors + explicit MoE `config.json` export in
  `internal/modelexport/huggingface.go`.
- **Planned W4 (`NorMuon` + `Polar Express` + Optional `8-bit` Momentum):**
  Upgrade WALDO's built-in `MuonAdamW` with Polar Express orthogonalization,
  NorMuon per-neuron variance normalization, optional blockwise 8-bit momentum
  compression, cautious weight decay, and FSDP compatibility (gated on live
  small-GPU ablation receipts).
- **Planned W5 (`InfiGrow` Progressive Depth Expansion):** Add a deterministic
  `base.grow` lineage transform mirroring `base.merge` (ADR 0084 / ADR 0085) for
  cycle-preserving depth stacking (`16L -> 24L`) with full `LINEAGE.json`
  provenance.
- **Schema-2 External Trainer Boundary:** Frontier model-specific seams (such as
  Multi-Head Latent Attention, external Engram lookup banks, Value Residuals,
  offline `Rho-1` token masks, or Mixture-of-Recursions) stay behind External
  Trainers / Compose Schema 2 rather than expanding Schema-1 core maintenance.

## Consequences

- Dense Schema-1 composes, forecasts, and existing checkpoints are unaffected.
- `waldo model forecast` accurately separates memory-bound total parameters from
  compute-bound active parameters before any GPU time is spent.
- Routing collapse, including single-layer entropy dips, becomes a first-class,
  validated observation signal.
- Built-in PyTorch/TorchTitan Sparse-MoE execution (W3) and external/NeMo
  backends implement the exact same compose contract and telemetry schema
  without changing user composes.
