# Plans

One section per branch, named after it; the roadmap is on md/waldito (`git show md/waldito:plans.md`).

## join-utils
Goal: join-utils to waldo upstream as one PR with join-diloco's DiLoCo work in it. It's #49, open
from the fork's join-utils (1449434): pushing the branch updates #49, whose title and body then
change. Worked in waldo-dev; join-utils is off upstream main, so its status.md and plans.md come out
in a last commit before the push.

### Steps
- [x] join-utils takes join-diloco: `git merge-base --is-ancestor join-utils join-diloco` (52cc1c8
      has 43bc94a, the prune fix), then on join-utils `git merge --ff-only join-diloco`. Done on the
      Mac 2026-12-20, with this plan's first commit on top.
- [ ] Merge waldo's main in (c07ed8a, #51: TorchTitan multi-host transport), resolve, run
      `gofmt -w .` and `./testing/all.sh`, then /vet-changes; fix the real findings. Merged (f82190f, no conflicts), tests pass at 2e8cbba; /vet-changes next.
- [x] The PR description, in join-utils' status section: what join adds, the prune fix, and the
      DiLoCo merge method (`diloco-nesterov-f32-v1`, momentum 0.9, learning rate 0.7) with the
      experiments so far on waldo-join's yardstick: diloco-1's merges 3.129, 3.067, 2.995, 2.904,
      against code-5's plain mean from the same start, 3.139, 3.109, 3.060, 3.012 (waldo-join's
      docs/experiments/outer-step-experiment.md) (drafted).
- [ ] Sign off every commit for upstream's DCO: `git rebase --signoff` from upstream main, which
      flattens join-diloco's two merges of join-utils; the user reads the commits first, since each
      sign-off is theirs. The Mac's pre-push hook refuses unsigned commits too.
- [ ] A last commit removes status.md and plans.md from join-utils.
- [ ] The Mac: /container-sync join-utils out, review, copy the body to prs/, push join-utils to the
      fork, and change #49's title and body.
- Decided (2026-12-21): `docs/JOIN-DILOCO-PLAN.md` stays out of the PR; ADR 0092 records the outer
  step (renumber with the other open PRs' ADRs if they land first).

### Review on #49 (kyleishie, 2026-12-08, at 1449434)
Eight inline comments and a title nit, on the three commits then in the PR (a44a68c bias_correction,
581bf41 config checks, 1449434 replay under the identity); all still apply to join-utils as it is.
gmk's review (2026-11-21, at 858e067) is answered by 581bf41; his runtime-identity point went in with
#48. Answer each comment on GitHub once its fix is pushed.
- [x] Workers take the Go rule for a live `gpu.throttle`: 0 or 0.01-1, not bool, not NaN/Infinity
      (`live_gpu_throttle` in internal/training/workers/mlx.py and internal/inference/workers/mlx.py);
      0.001 now makes `idle_after` sleep ~999x the step time (9e6579f).
- [x] A bad `gpu.throttle` or `training.checkpoint_minutes` in config.json stops every command,
      `waldo config set`/`unset` included, since `config.Load` refuses it: let set/unset of those
      keys fix it, or have the error name the file and the key to edit (a4977e4).
- [x] `bias_correction: false` with PyTorch fails before anything launches: in Go beside the backend
      checks (internal/training/mlx.go), or at least at the top of `Trainer.__init__`, not after
      `fully_shard` and `torch.compile` (2e8cbba).
- [x] MLX gets `bias_correction=` only when it's true, so an MLX older than the keyword still trains (2e8cbba).
- [x] `checkpoint_minutes` gets a lower bound (0.0001 means a checkpoint every step), or the docs say so (2e8cbba: the docs say so).
- [x] One spelling in errors: Go says `training.checkpoint_minutes`, the CLI `training.checkpoint-minutes` (a4977e4).
- [x] docs/MODEL-COMPOSE.md: `bias_correction`'s row names its default (unset, the backend's) (2e8cbba).
- [ ] Optional here, a follow-up is fine: join's `rebase` treats any failed `pull --rebase` as a lost
      slot, and `standDown` (`reset --hard @{u}`) drops the unpushed record; confirm a real conflict
      (unmerged paths, or `displaced`) first. Maybe also behind waldo-join's false "did not accept
      this merge".
- [x] Title and body cover every commit (the title still names what went in with #48): part of the
      PR description step (drafted in status.md).
