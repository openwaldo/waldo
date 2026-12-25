# ADR 0092: Step a merge from its base with an outer optimizer

Status: accepted
- Date: 2026-12-21

## Context

A join round (ADR 0088) averages units that each trained from the round's
base. On a 20M-parameter code model, one round's plain mean kept about a third
of the loss drop that training in lockstep on the same tokens reached. DiLoCo
(Douillard et al., 2023) closes much of that gap for local-SGD workers by
treating their averaged update as a gradient for an outer optimizer, Nesterov
momentum, rather than as the new weights. A merge is a mean (ADR 0085), and
changing its arithmetic needs a new method name.

## Decision

A merge can step from the model its parents trained from, by method
`diloco-nesterov-f32-v1`. For each weight, with `previous` that model, `mean`
the parents' `weighted-mean-f32-v1` before it is rounded to the parameter
dtype, and `m` the momentum:

```
delta = previous - mean
m     = momentum * m + delta
merge = previous - learning_rate * (momentum * m + delta)
```

- The step runs in float64, each multiply rounded by an explicit conversion,
  so every machine writes the same bytes. The merge is rounded to the
  parameter dtype, as a mean is, and `m` to float32. At momentum 0 and
  learning rate 1 it writes the plain mean's bytes.
- A compose names it as `base.outer: {method, momentum, learning_rate,
  previous, carry_momentum}` beside `base.merge`. Every parent must have
  trained from `previous` with no merge since, so the update is one round's.
- `MERGE.json` becomes schema 2 and adds `outer: {method, momentum,
  learning_rate, previous: {weights_sha256, momentum_sha256}}`. A plain merge
  stays schema 1, byte for byte.
- `m` is `momentum.safetensors`, one float32 tensor per weight tensor, in the
  merged origin and its BOM (role `outer-momentum`) and in its exports. A pull
  keeps it only if it fits the weights. `m` starts at 0, or, with
  `carry_momentum`, at the momentum `previous`'s own step left.
- In join, a plan's `merge: {method, momentum, learning_rate}` steps every
  round's merge from the round's base, and closers agree on the momentum as on
  the weights. A segment's first round starts `m` at 0 unless
  `across_segments: true` carries its base's momentum. A round of one accepted
  unit is taken whole, not stepped. A plan without `merge` takes the plain mean.

## Consequences

- The same parents, `previous`, momentum and step give the same `MERGE.json`
  and the same bytes on every machine. A step from other weights or another
  momentum is another merge.
- The outer step is opt-in. On that model, two arms from the same start, four
  rounds each, ended at 2.904 with it and 3.012 with the plain mean, about ten
  times the difference between seeds: one comparison at one size, not enough
  to change the default.
- A merge stepped this way carries its float32 momentum, twice the size of
  bfloat16 weights, in every package.
- A waldo from before this reads a schema-2 merge as its plain mean and drops
  `momentum.safetensors` on pull. It refuses a run file with `merge:`, so
  every identity in a run with the outer step is on a waldo that knows it.
