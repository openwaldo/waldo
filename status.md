# Status

join-utils goes to waldo upstream as one PR (#49) with join-diloco's DiLoCo in it. The roadmap is on
md/waldito (`git show md/waldito:plans.md`); these two files leave join-utils before the push.

## join-utils
Goal: join-utils as one upstream PR, #49, with join-diloco's DiLoCo work in it (plans.md).
Done: rebased onto upstream main c07ed8a as a straight line (2026-12-21; the tree matched the old
  tip byte for byte; the old tip is branch join-utils-before-rebase, to delete once the user is
  happy). kyleishie's review, all of it, the rebase/standDown item too (7800968: a rebase stopped by
  anything but a conflict in the run's records keeps the unpushed record). Three /vet-changes rounds
  (2026-12-21), every real finding fixed; the last, on the whole branch: prune reads real merge
  names with their hash (ee254d5: before it, the segment before was never pruned, and a base whose
  run had ended could be deleted), older `-rNNNN` runs' models kept (be005bd), gates' extra rounds
  counted (97e0ed2), one store per runs repo documented (8197a32), the old work/<directory> pruned
  (fa04a2f), the gate's mean in unit order (a2d40d0), submissions pinning momentum or JOIN-ROUND.json
  refused (4bac786), a stepped merge named by its step (867fad6), no outer step from NaN/Inf
  (5ff00d3), the nits (b308aeb). "More for #49": max_grad_norm in MLX, PyTorch refusing it
  (dc85a03); verified hashes cached per process (5d97ff0); a model from a base renamed into place
  only with its weights (47f9d23). ADR 0092 records the outer step; docs/JOIN-DILOCO-PLAN.md is out.
  `./testing/all.sh` passes at b308aeb (Linux arm64). The PR description is below.
Next: /vet-changes on the "More for #49" commits
  (dc85a03, 5d97ff0, 47f9d23, and 7800968), running; then the user's sign-off with
  `git rebase --signoff` from upstream main, every commit kept, no squash (the user's call,
  2026-12-21), the last commit that removes these two files, and re-review from gmk and kyleishie.
Needs me:
- The vet of the new commits, running; then the user reads the commits and approves the sign-off
  rebase.
Found:
- For join-etc (the user's word, 2026-12-21): skipping the final step's checkpoint is bigger than it
  looks. Go's observation check requires the selected step to match a persisted checkpoint
  (internal/model/observation.go:101) and counts only checkpointed evaluations as eligible, so the
  MLX worker can't drop the last one without that check taking the run's final weights instead.
  Propose: the worker selects the final step from the weights in memory, and the check accepts the
  final step as the run's artifact.
- For join-etc (the user's word, 2026-12-21): the Mac's old join patches
  (`git show md/waldito:patches/<name>.patch`). None applies (written against waldo-join-local,
  before #48), and none is in. join-small-simplifications restores helpers nothing calls now:
  dropped (the user's call). join-summarize prints `waldo model summary` of a completed run's final model (about 20 lines).
  join-filter-units makes units record filters (about 180 lines, a run-file format change; fits
  "pin each unit"). join-round-minutes closes late rounds with the units present (about 180 lines;
  changes what merges, so it needs a run).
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
  of one accepted unit is copied, not stepped, and a submission can't pin a momentum of its own. Its
  `MERGE.json` is schema 2, and every parent must have trained from `previous` with no merge since.
  Where a weight is NaN or Inf there's no step, as in the plain mean. Unset, a merge is the plain
  mean, as before.
- **Pruning.** Once a round's merge is agreed, each identity deletes what earlier rounds left: models,
  exports, fetched copies and the store's. The segment before goes once the next one runs, all but
  its final merge in the store. A run with `ended.yaml` beside its run file goes whole, and so does
  every other ended run in the runs repo, all but a merge a live run's `base` names and, while no
  run starts from it, its last merge, the latest in its line. A run with rounds left in its plan,
  counting what its gates may add, is still going before its next round begins. A trained unit
  goes once its submission is in. Runs are known by the names their run files give, and a run name
  can't hold `-r` and four digits, which another run's models would read as their round. Before
  this, a week's soak left 175 GB per identity.
- **Gates and scoring.** A closer scores the merge on each unit's held-out records and records the
  losses. A held-out gate reads those losses, rather than running waldo again, and can hold each unit
  to its own loss (ADR 0088). Its mean sums the losses in unit order, so every closer agrees.
- **Tokenizer.** A run's tokenizer `artifact_path` names a file in the run directory, not a link out
  of it, pinned with the run file. The tokenizer's training sample takes repeated content once.
- **Git.** Unpushed records replay under the identity's name, so a rebase works on a machine with no
  git identity of its own. A rebase stopped by anything but a conflict in the run's records keeps
  the unpushed record and says why, rather than dropping it as a lost slot.

**Training and config**
- `bias_correction: true` in a compose's training parameters makes MLX's AdamW apply bias correction,
  as the PyTorch backends always do; unset keeps each backend's own. `false` on PyTorch or TorchTitan
  is refused at build, before anything launches. MLX gets the keyword only when it's true, so an MLX
  older than it still trains.
- `training.checkpoint-minutes` and `gpu.throttle` are checked whenever the config loads or saves. A
  bad one stops every command but the `waldo config set` or `unset` that fixes it, and the error says
  which. The MLX workers read a live `gpu.throttle` by the same rule: 0, or 0.01 to 1, never a JSON
  `true` or `false`.
- `max_grad_norm` in a compose's training parameters makes MLX scale each update's gradients down to
  it, as `clip_grad_norm_` does; the run BOM records it. The PyTorch backends refuse it at build.
- A process hashes each artifact file once while its size and time stay as they were, so inspecting
  a merge's ancestors no longer re-hashes every weights file each time.
- A model composed from a base's weights is renamed into place only once they're copied in, so a
  crash no longer leaves a model nothing can inspect.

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
- A waldo from before this can't re-hash a run BOM that records `bias_correction` or
  `max_grad_norm`, and refuses it. The MLX worker's revision is r18.
- A merge stepped from its base is named by its step too, so closers on an older waldo name the
  same merge differently: every identity in a run with the outer step needs the same build. A plain
  merge's name is unchanged.
- Prune keeps work under `work/<run name>`: work an earlier waldo kept under the run's directory name
  goes, unless a run has that name. A store, and an identity's home, serve one runs repo.
- A run file whose tokenizer `artifact_path` is absolute, which a bootstrap read before, is now
  refused: the file moves beside the run file, where the pin covers it, and that starts the run
  afresh.
- The tokenizer's sample takes repeated records once, so training a tokenizer again on a corpus
  with repeats gives other bytes; the artifact records its new training input's hash.
- A run name can no longer hold `-r` and four digits.

#### Verification

`gofmt -l .` is empty, and `./testing/all.sh` passes on Linux arm64 at <the signed-off tip>; the real MLX, CUDA
and TorchTitan suites skip there. [The Mac: macOS arm64, and join's e2e on Apple Silicon.]

#### Contracts

docs/MODEL-JOIN.md (merge methods, gates, pruning, run names), docs/MODEL-COMPOSE.md (`base.outer`,
`MERGE.json` schema 2, `bias_correction`), docs/MODEL-EXPORTS.md (`momentum.safetensors`),
docs/MODEL-LIFECYCLE.md (checkpoint minutes), ADR 0088, and ADR 0092 (new: the outer step).

#### DCO

- [x] Every commit includes a `Signed-off-by` trailer (`git commit --signoff`).
