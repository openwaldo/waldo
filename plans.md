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
      `gofmt -w .` and `./testing/all.sh`, then /vet-changes; fix the real findings.
- [ ] The PR description, in join-utils' status section: what join adds, the prune fix, and the
      DiLoCo merge method (`diloco-nesterov-f32-v1`, momentum 0.9, learning rate 0.7) with the
      experiments so far on waldo-join's yardstick: diloco-1's merges 3.129, 3.067, 2.995, 2.904,
      against code-5's plain mean from the same start, 3.139, 3.109, 3.060, 3.012 (waldo-join's
      docs/experiments/outer-step-experiment.md).
- [ ] A last commit removes status.md and plans.md from join-utils.
- [ ] The Mac: /container-sync join-utils out, review, copy the body to prs/, push join-utils to the
      fork, and change #49's title and body.
- Open: `docs/JOIN-DILOCO-PLAN.md` (join-diloco's) goes upstream as it is, becomes an ADR (after
  upstream's 0091), or stays out of the PR.
