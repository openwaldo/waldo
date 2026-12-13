# Join's DiLoCo outer step: plan

A second named merge method beside `weighted-mean-f32-v1`, for join's rounds: DiLoCo's outer step,
Nesterov momentum on the averaged delta. On branch `join-diloco`, off `join-utils` (it needs the
merge scoring of 7f7f996; rebase when join-utils moves), so join-utils stays join upkeep. A plan
before code: the user reads this before any of it runs.

## Why

waldo-join's soak (waldo-join's `plans/merge-keeps-a-quarter.md`, 2026-12-10): code-2 round 0's merge
scores 4.968 on its units' held-out records, where one model trained by four identities in lockstep
on the same 64M tokens and 512 steps scores 4.188, and one model alone 3.693, all from 5.356. The
merge gets a third of lockstep's drop. DiLoCo (Douillard et al., 2023) closes most of that gap
between local-SGD workers with an outer optimizer on the round's averaged update: the workers' mean
is treated as a gradient step, not as the new weights.

A caution from the user's waldito experiments (2026-09-28; the results file is gone, the Mac
Claude's notes keep them): with 5 contributors, the Nesterov outer step at lr 0.7, mu 0.9 did worse
than the plain mean over 5 rounds (279 of 321 against 308 of 321). Splitting by skill failed with
every merge, where random shards of the same mix worked, and the gap closed by matching serial
steps per contributor, not data passes. So c's segment compares with b's plain mean on the
yardstick before it replaces anything, and tries a lower outer lr or mu as well as DiLoCo's.

## The method: `diloco-nesterov-f32-v1`

For each tensor, with `previous` the round's base (the merge the units trained from), `mean` the
units' merge as `weighted-mean-f32-v1` computes it, and `m` the momentum carried from the previous
merge:

```
delta = previous - mean
m     = mu * m + delta
merge = previous - lr * (mu * m + delta)       mu 0.9, lr 0.7 (DiLoCo's), plan fields
```

- **The mean is `weighted-mean-f32-v1`'s own**: the same code in `modelweights.Merge`, same order,
  same float32 sums. Only the outer step is new.
- **The outer step in float64**, on the float32 mean and the base's values widened, each multiply
  rounded by an explicit conversion as `Merge` does (Go may fuse a multiply into an add otherwise,
  and arm64 and amd64 closers must write the same bytes). Then `merge` rounds to the parameter
  dtype as the mean does, and `m` to float32. In float64, `previous - (previous - mean)` is exactly
  `mean`, so mu 0 and lr 1 give back `weighted-mean-f32-v1`'s bytes.
- **`m` travels with the merge**: `momentum.safetensors`, float32, one tensor per weight tensor,
  beside `model.safetensors` in the merge's origin, listed in its BOM (role `outer-momentum`), so
  the provenance covers it, and in its export, so join's package and the relay's `files` carry it
  and the next round's closers fetch it with the merge.
- **A segment's first merge starts with `m = 0`**: its base is the previous segment's final merge,
  whose momentum belongs to another schedule. Within a segment, round r's `m` is round r-1's.
- **The merge record names the outer step**: `MERGE.json` gains `outer: {method, momentum,
  learning_rate, previous: {weights_sha256, momentum_sha256}}` (no `momentum_sha256` when `m`
  starts at 0), so two closers given the same parents, base and momentum write the same record and
  the same bytes, and a merge from another `m` is another merge.

## Where it goes

- `internal/modelweights`: `MergeOuter(sources, weights, destination, Outer{Previous, Momentum,
  MomentumDestination, Mu, LearningRate})` writing the merge and the new momentum, beside `Merge`.
  It runs in `Merge`'s own loop, not on its output file: the rung trains in bfloat16, and the
  merge file's mean is rounded to it, an error about the size of a round's update; the step needs
  the float32 mean before that rounding.
- `internal/model/merge.go`: the compose's `base:` takes `outer: {method, momentum, learning_rate,
  previous: <model>}` beside `merge:`; `mergeRecord` writes the `outer` field and the method name;
  `mergeOrigin` runs the mean, then the outer step, and adds `momentum.safetensors` to the origin.
  `docs/MODEL-COMPOSE.md` says how.
- `internal/join`: the plan's `merge: {method: diloco-nesterov-f32-v1, momentum: 0.9,
  learning_rate: 0.7}`, `weighted-mean-f32-v1` when absent; `Joiner.merge` writes the `outer`
  block, naming the round's base, and fetches the base's momentum with it. Verification, gates,
  scoring and pruning are unchanged (pruning keeps a merge's momentum with it).
  `docs/MODEL-JOIN.md` says how.

## Momentum across segments (2026-12-13)

diloco-1 (waldo-join's `plans/outer-step-experiment.md`) dropped 0.056, 0.062, 0.072 and 0.091 on
the yardstick in its four rounds: the drops grow as momentum builds. A segment's first merge starts
`m` at 0, so the next segment throws away what four rounds built, and its first drop falls back
toward 0.056. The reason above for starting at 0 ("another schedule") holds when segments differ;
an experiment's arms and a series' rolls are the same schedule, segment after segment.

- **Opt-in, per plan:** `merge: {method, momentum, learning_rate, across_segments: true}`. With it,
  a segment's round 0 carries its base's momentum, if the base holds one (the previous segment's
  final merge, by the outer step). Without it, or with a base that has none (a plain mean, a round
  of one unit, a bootstrap), `m` starts at 0, as now.
- **Only `outerFrom` changes**: `carry = (round > 0 || across_segments) && the base holds
  momentum.safetensors`. The compose's `carry_momentum`, the record's `momentum_sha256`, the
  package, the pull's check and the closers' agreement on the momentum all work as within a
  segment already: the base is pulled the same way at round 0 as at round 1.
- **relay.py branch** takes `across_segments` in `--merge`, so an arm can continue a DiLoCo arm.
- **Mixed schedules:** `m` is a sum of deltas, not scaled by lr, so carrying it into a segment with
  another lr is sound; another mu changes how fast the old `m` decays, which is the new segment's
  choice. A segment whose weights changed shape (a rung that grows the model) has a base without
  momentum, so it starts at 0.

**Measuring it** (cheap, one round of units): branch a segment from diloco-1's final merge with
`across_segments: true`. Its round 0 merge carries diloco-1's momentum. The Mac keeps that round's
units, and merges them once more by hand with `carry_momentum: false`: the same units from the same
base, fresh against carried, minutes apart, on the yardstick. If carried wins, later segments carry.

## Tests, first

- mu 0 and lr 1 give `weighted-mean-f32-v1`'s bytes exactly, tensor for tensor, bf16 and f32.
- Two rounds on small tensors against values worked by hand: `m` and the merge after each.
- Determinism: the same parents, base and momentum give the same `MERGE.json` and bytes twice.
- The momentum file is in the origin's BOM and the export; round 0 of a segment starts at 0.
- join: a plan naming the method merges with it, and the e2e (`model-join.sh`, Apple Silicon) runs a
  two-round segment with it.

## Steps

- [x] The user reads this plan (and waldo-join's `plans/mixed-units.md`): agreed, 2026-12-11.
- [x] `modelweights.MergeOuter`, its tests (2026-12-11): two rounds by hand, the plain mean's
  bytes at mu 0 and lr 1, the float32 mean, the same bytes twice, and what it refuses.
- [x] The compose's `outer:` block, the record, the origin's momentum; their tests (2026-12-12). The block
  names whether to carry `previous`'s momentum (`carry_momentum`), so join says when a segment starts it
  at 0, and refuses a `previous` that isn't in every parent's history.
- [x] join's plan field and `Joiner.merge`; its tests (2026-12-12). The momentum travels as
  `momentum.safetensors` in the merge's package: export copies it while the weights are the
  merge's, a pull keeps it if it fits the weights, and closers agree on it as on the weights. A
  round of one accepted unit is taken whole, so the next round's momentum starts at 0.
- [x] The e2e on the Mac: `JOIN_MERGE='{method: diloco-nesterov-f32-v1, momentum: 0.9,
  learning_rate: 0.7}'` with `JOIN_POSTTRAIN_CORPUS` set, so round 2 carries round 1's momentum
  (2026-12-11: ok).
- [x] A segment with it: diloco-1, on b's mixed units, drops growing each round (2026-12-13); beside
  b's plain mean (code-5) when it ends. The lr sweep found DiLoCo's 1.33 scale already the best.
- [x] Momentum across segments ("Momentum across segments"): `across_segments`, its tests
  (2026-12-13); the relay's `--merge` in waldo-join.
- [ ] The one-round measure: a segment from diloco-1's final merge, carried against fresh.
