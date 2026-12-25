# Distributed training with `waldo model join`

`waldo model join` lets many machines train one model with no coordinator. A
run lives in a git repository: a plan plus signed records of every unit of
work. Every model it produces traces back to its corpora. Design:
[ADR 0088](adr/0088-distributed-training-through-signed-records.md).

```bash
waldo model join <runs-repo> <run-dir> --identity <name> [--once] [--rounds <n>] [--email <address>] [--key <path>] [--wait <seconds>]
```

Each pass does the next piece of work and commits its record. `--once` does one
piece; `--rounds <n>` stops after n rounds merge; otherwise join loops until the
run completes. An identity keeps its key, clone, and models in
`~/.waldo/join/<identity>/`; interrupted training resumes from its checkpoint.
A failed pass, such as one cut off by a network drop, is retried up to six times,
waiting twice `--wait` and doubling each time, before join exits.

## Runs repository

```
runs/<run>/
  run.yaml                               # the run file: a compose with a join block
  rounds/round-NNNN/
    claims/<slot>[.<attempt>].yaml(.sig) # slot: <unit>-<n> or close-<n>
    submissions/<unit>-<identity>.yaml(.sig)
    merges/<identity>.yaml(.sig)
```

A run file is an ordinary compose ([Model compose](MODEL-COMPOSE.md)) with a
`join:` block, so `waldo model train baseline run.yaml` trains the same model
alone. For each unit and round, join cuts a compose from it: one stage, the
round's merge as `base`, the unit's data, seed, and budget.

```yaml
join:
  name: python-v1
  units: {u0: [TheAlgorithms/Python], u1: [pallets/flask, httpie/cli]}
  replicas: 2
  store: file:///srv/waldo-join
  identities: {alice: {key: ssh-ed25519 AAAA...}}
  rounds: {bootstrap_tokens: 2000000, pretrain: 4, tokens_per_round: 8192000, posttrain: 10, epochs_per_round: 8}
```

| `join` key | Meaning |
| --- | --- |
| `name`, `units` | Run name, with no `-r` and four digits in it, which another run's models would read as their round (pruning leaves alone the models of a run named so before); unit to the sources its pre-training reads. Fine-tuning units take slices of the first corpus. |
| `replicas`, `closers` | Identities per unit per round; identities closing each round (default 3, majority decides). |
| `claim_minutes` | How long a claim holds its slot. Default 60. |
| `store`, `identities` | `file:///path`, a store for one runs repo's runs, which it keeps by run name; name to `{key: <ssh public key>}`. |
| `rounds` | `bootstrap_tokens`, `pretrain` rounds of `tokens_per_round`, `posttrain` rounds of `epochs_per_round`. |
| `base` | Optional starting model instead of a bootstrap: `model`, `url` (`file://`), `model_sha256`, `files`. |
| `gates` | Optional bar per stage; see [Gates](#gates). |
| `merge` | Optional outer step: `{method: diloco-nesterov-f32-v1, momentum, learning_rate}`, and `across_segments: true` to carry momentum into a segment's first round; see [Judging and closing](#judging-and-closing). |
| `replica_tolerance`, `replica_floor` | Agreement thresholds; defaults 0.25 and 0.001. |
| `min_steps_per_round` | Minimum steps per unit. |

## Rounds

Round 0 bootstraps on every unit's sources (training the tokenizer, if the run
file asks), or starts from `base`. Each later round starts from the previous
merge. An identity claims a slot, then trains a unit or closes the round; a
claim not followed by its record within `claim_minutes` can be retaken, and a
retaken closing slot votes with its new holder's merge.

Once a round's merge is agreed, nothing reads an earlier round again, so each
identity deletes what earlier rounds left: their models, exports, fetched
copies and the store's, its own and others' fetched into it. The run that
`base` came from goes as soon as this one runs, all but that final merge; once
round 0 is agreed, the merge goes too, all but its copies in the store. If that
run goes on past the base (its next round is in the runs repo beside this
one, or its plan has rounds after the base, counting every round its gates
may add), only its rounds before the base go, until whoever ends it writes
`ended.yaml` beside its run file. Every other run beside this one with
`ended.yaml` goes whole on each pass, all but its last merge while no run
starts from it: the latest in its line, for whoever plans the next segment.
Nothing goes that a live run's `base` names, whichever run made it. Runs are known by the `name` in their run files,
whatever their directories are called, and a pass that meets a run file it
can't read deletes nothing. An identity keeps a run's work under `work/<name>`,
by the run's name, in its home, `~/.waldo/join/<identity>`, which serves every
runs repo it joins. Run names are unique only within one runs repo, so a store
serves one runs repo, and the runs repos an identity joins don't share a run
name: two runs of one name would share their directories, and an `ended.yaml`
beside one would prune the other.

Every record pins a hash of the run file, its gate files and its tokenizer
artifact, so editing the run starts it afresh. A unit already submitted trains
again then: join removes a trained unit, checkpoints and all, once its
submission is in, which also leaves `waldo model forecast` no runs of the
identity's to calibrate from. A trained tokenizer's
`artifact_path` names a file in the run directory, reached through no link.
Each unit holds out the
same records every round, so its losses compare across rounds.

## Judging and closing

A closer sets aside replicas that started from other weights, trained other
tokens, parameters, or corpora, or whose provenance doesn't check; scores the
rest with `--evaluate-only`;
and accepts the replica most others agree with. Accepted units merge by
token-weighted mean ([ADR 0085](adr/0085-merge-models-with-a-common-ancestor.md)), and
scores the merge on each unit's same held-out records, so the merge record holds
the round's start, replica and merged losses.

With `merge` in the plan, a round that has a base merges by DiLoCo's outer step
from it instead (the compose's `base.outer`, [MODEL-COMPOSE](MODEL-COMPOSE.md#outer-step)):
the units' mean is an update from the base, taken with Nesterov momentum. The
momentum starts at 0 in a segment's round 0, whose base is another run's merge,
and in a bootstrap's round 1; after that, each round carries the momentum the
base's package holds. With `across_segments: true` in `merge`, a segment's round 0
carries its base's momentum too, when the base holds one (the last segment's final
merge, by the outer step), so momentum built over one segment goes on into the next.
A round of one accepted unit takes it whole, so the next
round's momentum starts at 0 again: a submission that pins `momentum.safetensors`
or `JOIN-ROUND.json` in any case of its name, a merge's files and never a trained unit's, is refused. The
merge record's `method` is `diloco-nesterov-f32-v1`. Any record pinning two file names that differ only in case,
one file on a case-insensitive filesystem, is refused too.

The round is decided by the first merge a majority of closing slots sign: the
same weights, configuration, tokenizer, provenance, and outer momentum.
Each merge publishes its accepted units' run BOMs, the union of their training
closures ([ADR 0089](adr/0089-publish-training-provenance-across-lineage.md)),
`JOIN-ROUND.json`, linking the weights back to the signed records, and with an
outer step `momentum.safetensors`, which the next round's closers import with it.

## Gates

```yaml
  gates:
    - {after: pretrain, heldout_loss_at_most: 1.6, extra_rounds: 3}
    - {after: posttrain, evaluation: eval-bom.json, evaluator: [python3, evaluate_python.py], extra_rounds: 4}
```

A stage's last round checks its gate; a failed gate adds rounds up to
`extra_rounds`, and one that never passes stops the run. `heldout_loss_at_most`
holds the units' mean held-out loss to one number, or each unit to its own
(`{python: 1.2, go: 1.0}`); the merge records each unit's loss either way. Evaluators that run
model-written code should only be used on models you would run anyway.

## Testing

`testing/e2e/model-join.sh` (opt-in, `WALDO_E2E_JOIN=1`) trains three
identities through a local runs repository; one free-rides, another closes
dishonestly, and the test asserts both are caught.

## Limits

- A colluding majority of closers or replicas is not defended against.
- A copied replica passes as agreement (commit-reveal would stop it).
- The plan's author is trusted; records pin the plan.
