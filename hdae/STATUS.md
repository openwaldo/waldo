# Status

- Active skill: `hdae-development`
- Skill path: `/Users/gmk/.codex/skills/hdae-development/SKILL.md`
- Reload after context shift: required
- Active gate: `gates-todo/1-torchtitan-gpudirect-throughput.md`
- Evidence: raw four-rank NCCL reaches about 330 Gbit/s; the regression was PyTorch's roughly 160
  25 MiB reductions for a 3.85 GiB FP32 gradient. Multi-node 128 MiB buckets plus at least eight
  NCCL channels raise four-H200 throughput from 44.554K to 72.510K tokens/sec versus a corrected
  two-H200 72.653K denominator (99.8% retention). Deterministic gradient/checkpoint conformance
  passes; PR https://github.com/openwaldo/waldo/pull/51
- Limitations: fixed-global-batch strong scaling is the acceptance workload; weak-scaling batch
  changes must be reported separately; no running model training was modified or interrupted
- Exact next action: run focused and full repository validation, commit the remediation, update PR
  51, and stop for renewed human acceptance
