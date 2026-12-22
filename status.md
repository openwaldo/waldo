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
  counted (97e0ed2), one store per runs repo documented (8197a32), the gate's mean in unit order (a2d40d0), submissions pinning momentum or JOIN-ROUND.json
  refused (4bac786), a stepped merge named by its step (867fad6), no outer step from NaN/Inf
  (5ff00d3), the nits (b308aeb). "More for #49": max_grad_norm in MLX, PyTorch refusing it
  (dc85a03); a model from a base renamed into place only with its weights (47f9d23). The vet of
  those (2026-12-21), the user taking the recommended fixes: the hash cache (5d97ff0) and the old
  work/<directory> removal (fa04a2f) reverted, since a key of path, size and time accepted other
  bytes and an identity's home serves every runs repo it joins (05aae1a); a rebase stands down on
  any run's lost slot (78da152); one NaN (d37e23b); a run BOM with bias_correction or max_grad_norm
  is schema 2 (09c46c5); merge files refused in any case (ebf3ee0); a killed compose's leftovers
  swept (bdffb50); a gate on a stage without rounds adds none (fc36e8a); a test nit (dac1152). A
  vet of those (2026-12-22), fixes 1-5 the user's pick: a rebase stands down only on claims
  (1e43fe4: standing down on any conflict let junk at an identity's own path drop its submission),
  two names for one file refused (5c93869), the sweep lists the root (adcbf4c), ADR 0093 for run BOM
  schema 2 and the PR draft's account of it corrected.
  ADR 0092 records the outer step; docs/JOIN-DILOCO-PLAN.md is out. The PR description is below.
Next: (`./testing/all.sh` passes at eaa34b8, Linux arm64) the user's sign-off with
  `git rebase --signoff` from upstream main, every commit kept, no squash (the user's call,
  2026-12-21), the last commit that removes these two files, and re-review from gmk and kyleishie.
Needs me:
- The user reads the commits and approves the sign-off rebase.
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
- For join-etc (the vet, 2026-12-21): caching verified hashes (reverted, 5d97ff0). A key of path,
  size and time accepted a same-size rewrite 185 times in 200 (a coarse mtime clock). Propose: add
  inode and ctime, skip files written in the last second (git's racy rule), and cache only within
  one ancestor walk.
- For join-etc (the vet, 2026-12-21): `mergeDigest` leaves out each unit's tokens, the merge's
  weights, so a unit with the same sha and other tokens reuses an export built with other weights.
  Propose: hash `Tokens` into each unit line (renames plain merges, so a mixed fleet needs one build).
- For join-etc (the vet, 2026-12-21): work an earlier waldo kept under a run's directory name,
  `work/<directory>`, is never removed; the removal was reverted (fa04a2f) because the home serves
  every runs repo an identity joins. Propose: remove it only when every entry in it is that run's.
- For join-etc (the vet, 2026-12-22): `standDown` resets the clone to upstream, so an unpushed commit
  that conflicts with nothing goes too, when a clone holds two (two runs of one repo, or two `join`
  processes in one clone). Repro: the vet's TestAdversaryStandDownDropsANonConflictingRecord, saved
  at /tmp/claude-1000/s/658423086450/scratchpad/vet5-tests/adversary_join_test.go. Propose: skip only
  the stopped commit (`git rebase --skip`) and keep the rest; a lock on the clone.
- For join-etc (the vet, 2026-12-22; older than this branch's fixes): a pass killed between writing a
  signed record and committing it leaves the file untracked: the clone reads it as valid, and once
  another identity commits that path every sync fails ("untracked working tree files would be
  overwritten"). Propose: sync cleans uncommitted files under the runs tree first.
- For join-etc (the vet, 2026-12-22; on main since 2a24a44): any file at `merges/<identity>.yaml`,
  signed or not, marks that identity merged (internal/join/state.go:167), so junk there stops it
  closing the slot it won. Propose: count only validly signed merges.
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
  git identity of its own. A rebase that stops only on other identities' claims, of any run the clone
  serves, stands down as a lost slot; one stopped by anything else keeps the unpushed record and says
  where. A submission pinning a merge's file, in any case of its name, is refused, and so is any record
  pinning two file names that differ only in case.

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
- A model composed from a base's weights is renamed into place only once they're copied in, so a
  crash no longer leaves a model nothing can inspect; the next compose sweeps a killed one's
  half-made directory once it's a day old.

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
spelling of the key; a `pull --rebase` stopped by anything but another identity's claim no longer
reads as a lost slot.

#### Compatibility

- Runs that don't use the new features write the same bytes and hashes as before: `outer`,
  `bias_correction` and the new capability are omitempty, and a plain merge's `MERGE.json` is
  unchanged at schema 1.
- A waldo from before this reads an outer step's schema-2 `MERGE.json` as its plain mean, and drops
  `momentum.safetensors` on pull; it refuses a run file with `merge:`, so every identity in a run
  with the outer step is on this one.
- A run BOM that records `bias_correction` or `max_grad_norm` is schema 2 (ADR 0093); any other is
  schema 1, as before. A waldo from before this can't re-hash it, and refuses it as a run that
  doesn't match its model pin; from this one on, a schema waldo doesn't know is refused by name. The
  MLX worker's revision is r18.
- A merge writes any NaN as the one NaN `0x7fc00000`, so closers on amd64 and arm64 write the same
  bytes; a NaN from a source with other bits now writes other bytes.
- A merge stepped from its base is named by its step too, so closers on an older waldo name the
  same merge differently: every identity in a run with the outer step needs the same build. A plain
  merge's name is unchanged.
- Prune keeps work under `work/<run name>`; work an earlier waldo kept under the run's directory name
  stays. A store serves one runs repo; an identity's home serves every runs repo it joins, so those
  repos don't share a run name.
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
docs/MODEL-LIFECYCLE.md (checkpoint minutes, run BOM schema 2), ADR 0088, ADR 0092 (new: the outer
step), and ADR 0093 (new: run BOM schema 2).

#### DCO

- [x] Every commit includes a `Signed-off-by` trailer (`git commit --signoff`).
