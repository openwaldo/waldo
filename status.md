# Status

join-utils goes to waldo upstream as one PR (#49) with join-diloco's DiLoCo in it. The roadmap is on
md/waldito (`git show md/waldito:plans.md`); these two files leave join-utils before the push.

## join-utils
Goal: join-utils as one upstream PR, #49, with join-diloco's DiLoCo work in it (plans.md).
Done: waldo's main merged in (f82190f, no conflicts); kyleishie's review, all but the optional
  rebase item: 9e6579f (the workers' live gpu.throttle), a4977e4 (a bad live setting stops all but the
  set or unset that fixes it; one spelling of the key), 2e8cbba (bias_correction: false refused at
  build on PyTorch backends, the keyword to MLX only when on, docs). /vet-changes (2026-12-21), the
  user's picks fixed: 0212d2f (prune: a base's run part must be a run name, so `waldo-..-r0001-merge`
  can't climb out of work/; runs known by their run files' names; every live run's base kept in every
  sweep; nothing pruned beside an unreadable run file; plan.check refuses `-rNNNN` in run names),
  8b6990b (no tokenizer through a linked directory), 7ee4b5c (the outer step refuses NaN/Inf or
  overflowing momentum), 1765ca8 (MLX's checkpoint_minutes refuses a JSON bool), 2e294e3
  (MODEL-JOIN). The rest of the vet, all fixed at the user's word (2026-12-21): 99c6203 (an ended
  run keeps its last merge while no run starts from it, the latest in its line; a run with rounds
  left in its plan, or a gate on its last stage, is still going before its next round begins),
  bc2ad06 (an outer step's previous is each parent's round start), e4ad5cc (one outer range check),
  f0c7b0c (momentum isn't a shard in a sharded pull; MODEL-EXPORTS names it), 98da815 (an outer
  step's MERGE.json is schema 2; unknown merge schemas refused), a975122 (MLX worker r18). The
  absolute tokenizer path, the tokenizer dedupe's bytes, and older waldo with `bias_correction` are
  in the PR's Compatibility section. `./testing/all.sh` passes at 99c6203 (Linux arm64). The PR
  description is below.
  ADR 0092 records the outer step, and docs/JOIN-DILOCO-PLAN.md is out (the user's call).
Next: plans.md's "More for #49" (added from the Mac 2026-12-20: four tiny fixes and the old patches'
  check), /vet-changes on those commits; then the sign-off step (the user reads the commits first),
  the last commit that removes these two files, then re-review from gmk and kyleishie.
Needs me:
- Read the commits, then the sign-off rebase.
Found:
- `internal/modelquant`'s `TestProbeVersionExcusesOnlyTheUsageRefusal` crashes a shell with SIGSEGV on
  purpose, and where core dumps are on (this container: `ulimit -c` unlimited, `core_pattern` core)
  each `./testing/all.sh` leaves a 400 KB `internal/modelquant/core`. Fix, on main: `ulimit -c 0`
  before the `kill -SEGV $$` in both crashing scripts.

### PR description (draft)
Title: Join: DiLoCo's outer step as a merge method, pruning, per-unit gates and scored merges; bias_correction and live config checks

`waldo model join` landed with #48. This PR is what running it for real has taught since: weeks of
three identities training a 20M code model through a relay, around the clock. It also carries this
PR's first two training changes, now with kyleishie's review answered. One PR rather than two, so
it's one review.

#### What changed

**Join**
- **DiLoCo's outer step as a merge method.** A plan's `join.merge: {method: diloco-nesterov-f32-v1,
  momentum, learning_rate}` steps each round's merge from the round's base, Nesterov momentum on the
  float32 mean (`modelweights.MergeOuter`), instead of taking the plain mean. A compose's `base.outer`
  records the step; the momentum travels in the merge's package and the origin's
  `momentum.safetensors`, and closers agree on it as on the weights. Momentum carries within a
  segment, and `merge.across_segments: true` carries it into the next segment's first round. A round
  of one accepted unit is copied, not stepped. Its `MERGE.json` is schema 2, and every parent must
  have trained from `previous` with no merge since. Unset, a merge is the plain mean, as before.
- **Pruning.** Once a round's merge is agreed, each identity deletes what earlier rounds left: models,
  exports, fetched copies and the store's. The segment before goes once the next one runs, all but
  its final merge in the store. A run with `ended.yaml` beside its run file goes whole, and so does
  every other ended run in the runs repo, all but a merge a live run's `base` names and, while no
  run starts from it, its last merge, the latest in its line. A run with rounds left in its plan
  counts as still going before its next round begins. A trained unit
  goes once its submission is in. Runs are known by the names their run files give, and a run name
  can't hold `-r` and four digits, which another run's models would read as their round. Before
  this, a week's soak left 175 GB per identity.
- **Gates and scoring.** A closer scores the merge on each unit's held-out records and records the
  losses. A held-out gate reads those losses, rather than running waldo again, and can hold each unit
  to its own loss (ADR 0088).
- **Tokenizer.** A run's tokenizer `artifact_path` names a file in the run directory, not a link out
  of it, pinned with the run file. The tokenizer's training sample takes repeated content once.
- **Git.** Unpushed records replay under the identity's name, so a rebase works on a machine with no
  git identity of its own.

**Training and config**
- `bias_correction: true` in a compose's training parameters makes MLX's AdamW apply bias correction,
  as the PyTorch backends always do; unset keeps each backend's own. `false` on PyTorch or TorchTitan
  is refused at build, before anything launches. MLX gets the keyword only when it's true, so an MLX
  older than it still trains.
- `training.checkpoint-minutes` and `gpu.throttle` are checked whenever the config loads or saves. A
  bad one stops every command but the `waldo config set` or `unset` that fixes it, and the error says
  which. The MLX workers read a live `gpu.throttle` by the same rule: 0, or 0.01 to 1, never a JSON
  `true` or `false`.

#### Does DiLoCo earn its place?

On waldo-join's yardstick, the mean held-out loss over Go, Python, Rust and TypeScript, two arms from
the same start (3.185), six mixed units a round, four rounds:

| round | plain mean | DiLoCo (momentum 0.9, lr 0.7) |
|---:|---:|---:|
| 0 | 3.139 | 3.129 |
| 1 | 3.109 | 3.067 |
| 2 | 3.060 | 2.995 |
| 3 | 3.012 | 2.904 |

DiLoCo is ahead by 0.108 after four rounds, about ten times the difference between seeds (about
0.01), and its lead grows every round as its momentum builds. It's one pair of runs at 20M
parameters, so DiLoCo is opt-in per plan and the plain mean stays the default. The record:
waldo-join's docs/experiments/outer-step-experiment.md.

#### Review

kyleishie, thank you; each comment is answered in its thread. The workers take Go's rule for a live
`gpu.throttle`; a bad live setting no longer locks out the command that fixes it; `bias_correction:
false` on PyTorch fails before launch; MLX gets the keyword only when it's on; the docs name
`bias_correction`'s default and say a short `checkpoint-minutes` saves every step; errors use one
spelling of the key. The rebase point (any failed `pull --rebase` read as a lost slot) I'd like to
take in a follow-up.

#### Compatibility

- Runs that don't use the new features write the same bytes and hashes as before: `outer`,
  `bias_correction` and the new capability are omitempty, and a plain merge's `MERGE.json` is
  unchanged at schema 1.
- A waldo from before this reads an outer step's schema-2 `MERGE.json` as its plain mean, and drops
  `momentum.safetensors` on pull; it refuses a run file with `merge:`, so every identity in a run
  with the outer step is on this one.
- A waldo from before this can't re-hash a run BOM that records `bias_correction`, and refuses it.
  The MLX worker's revision is r18.
- A run file whose tokenizer `artifact_path` is absolute, which a bootstrap read before, is now
  refused: the file moves beside the run file, where the pin covers it, and that starts the run
  afresh.
- The tokenizer's sample takes repeated records once, so training a tokenizer again on a corpus
  with repeats gives other bytes; the artifact records its new training input's hash.
- A run name can no longer hold `-r` and four digits.

#### Verification

`gofmt -l .` is empty, and `./testing/all.sh` passes on Linux arm64 at 99c6203 (before the sign-off rebase); the real MLX, CUDA
and TorchTitan suites skip there. [The Mac: macOS arm64, and join's e2e on Apple Silicon.]

#### Contracts

docs/MODEL-JOIN.md (merge methods, gates, pruning, run names), docs/MODEL-COMPOSE.md (`base.outer`,
`MERGE.json` schema 2, `bias_correction`), docs/MODEL-EXPORTS.md (`momentum.safetensors`),
docs/MODEL-LIFECYCLE.md (checkpoint minutes), ADR 0088, and ADR 0092 (new: the outer step).

#### DCO

- [x] Every commit includes a `Signed-off-by` trailer (`git commit --signoff`).
