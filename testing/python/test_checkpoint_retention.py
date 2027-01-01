# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

# internal/training/workers/mlx.py and pytorch.py import mlx and torch, so this
# pulls Trainer.prune_checkpoints and the checkpoint-trash helpers out of each
# source via ast and exercises them with only the standard library.

import ast
import math
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MLX_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "mlx.py")
PYTORCH_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "pytorch.py")
WORKER_PATHS = [MLX_WORKER_PATH, PYTORCH_WORKER_PATH]


def parse_worker(worker_path):
    with open(worker_path, encoding="utf-8") as source_file:
        return ast.parse(source_file.read(), filename=worker_path)


def trainer_method(worker_path, name):
    tree = parse_worker(worker_path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Trainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"{worker_path} has no Trainer.{name}")


def load_prune_namespace(worker_path, events, **overrides):
    method = trainer_method(worker_path, "prune_checkpoints")
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "os": os,
        "shutil": shutil,
        "IS_PRIMARY": True,
        "torch": None,
        "emit": lambda kind, **payload: events.append(payload.get("event")),
    }
    namespace.update(overrides)
    exec(compile(module, worker_path, "exec"), namespace)
    return namespace


def load_sweep(worker_path):
    tree = parse_worker(worker_path)
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "sweep_checkpoint_trash"),
        None,
    )
    if function is None:
        raise AssertionError(f"{worker_path} has no sweep_checkpoint_trash")
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"os": os, "shutil": shutil}
    exec(compile(module, worker_path, "exec"), namespace)
    return namespace["sweep_checkpoint_trash"]


def make_checkpoints(root, steps):
    directories = {}
    for step in steps:
        path = os.path.join(root, "checkpoints", f"step-{step:08d}")
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "model.safetensors"), "wb") as file:
            file.write(b"x" * (100 * step))
        with open(os.path.join(path, "state.json"), "wb") as file:
            file.write(b"{}")
        directories[step] = path
    return directories


def directory_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


class FakeTrainer:
    def __init__(self, root, keep, step_number=5, resume=None, checkpoints=None, evaluations=None, distributed=False, device=None):
        self.artifact_directory = root
        self.parameters = {} if keep is None else {"keep_last_checkpoints": keep}
        self.step_number = step_number
        self.resume = resume
        self.distributed = distributed
        self.device = device
        self.checkpoints = list(checkpoints) if checkpoints is not None else [{"step": step} for step in range(1, 6)]
        self.evaluations = list(evaluations) if evaluations is not None else []


def evaluation(step, loss):
    return {"step": step, "tokens": step * 100, "metrics": {"heldout_loss": loss}}


class CheckpointRetentionTest(unittest.TestCase):
    """training.keep_last_checkpoints prunes old checkpoints after each save (openwaldo/waldo#66)."""

    def temp_root(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def test_keep_three_prunes_two_oldest(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                directories = make_checkpoints(root, [1, 2, 3, 4, 5])
                expected_freed = directory_size(directories[1]) + directory_size(directories[2])
                partial = os.path.join(root, "checkpoints", "step-00000006.tmp-1234")
                os.makedirs(partial)
                with open(os.path.join(partial, "model.safetensors"), "wb") as file:
                    file.write(b"partial")
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 3)
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(
                    remaining,
                    ["step-00000003", "step-00000004", "step-00000005", "step-00000006.tmp-1234"],
                )
                self.assertEqual(len(events), 2)
                self.assertEqual([event["step"] for event in events], [1, 2])
                self.assertTrue(all(event["kind"] == "checkpoint_pruned" for event in events))
                self.assertEqual(sum(event["freed_bytes"] for event in events), expected_freed)
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [3, 4, 5])
                self.assertFalse(os.path.exists(directories[1]))
                self.assertFalse(os.path.exists(directories[2]))

    def test_default_keep_absent_or_zero_prunes_nothing(self):
        for worker_path in WORKER_PATHS:
            for keep in (None, 0):
                with self.subTest(worker=os.path.basename(worker_path), keep=keep):
                    root = self.temp_root()
                    make_checkpoints(root, [1, 2, 3, 4, 5])
                    events = []
                    prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                    trainer = FakeTrainer(root, keep)
                    prune(trainer)
                    self.assertEqual(len(os.listdir(os.path.join(root, "checkpoints"))), 5)
                    self.assertEqual(events, [])
                    self.assertEqual(len(trainer.checkpoints), 5)

    def test_resume_step_is_never_pruned_when_paths_are_flat(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                # Multi-host prepareResume stages flat files under a run-id
                # directory; protection must use the resume step, not the path.
                flat_path = os.path.join(root, "resume", "run-id", "model.safetensors")
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 2, resume={"step": 1, "paths": [flat_path]})
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(
                    remaining,
                    ["step-00000001", "step-00000004", "step-00000005"],
                )
                self.assertEqual([event["step"] for event in events], [2, 3])
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [1, 4, 5])

    def test_resume_step_ignores_misleading_path_directory_names(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                misleading = os.path.join(root, "checkpoints", "step-00000002", "model.safetensors")
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 2, resume={"step": 1, "paths": [misleading]})
                prune(trainer)
                self.assertEqual([event["step"] for event in events], [2, 3])
                self.assertFalse(os.path.exists(os.path.join(root, "checkpoints", "step-00000002")))

    def test_keep_at_least_the_count_prunes_nothing(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 5)
                prune(trainer)
                self.assertEqual(len(os.listdir(os.path.join(root, "checkpoints"))), 5)
                self.assertEqual(events, [])

    def test_mlx_rejects_nonfinite_loss_before_saving_a_checkpoint(self):
        method = trainer_method(MLX_WORKER_PATH, "record_evaluation")
        error = next(node for node in parse_worker(MLX_WORKER_PATH).body
                     if isinstance(node, ast.ClassDef) and node.name == "NumericalIntegrityError")
        namespace = {"math": math, "emit": mock.Mock()}
        module = ast.Module(body=[error, method], type_ignores=[])
        exec(compile(module, MLX_WORKER_PATH, "exec"), namespace)

        trainer = FakeTrainer(self.temp_root(), keep=1, step_number=1, checkpoints=[])
        trainer.evaluation_sequences = [object()]
        trainer.consumed_tokens = trainer.evaluation_token_targets = 1
        trainer.begin = {"evaluation_set": {"text_bytes": 1}}
        trainer.save_checkpoint = mock.Mock()
        for loss in (math.nan, math.inf, -math.inf):
            with self.subTest(loss=loss):
                trainer.evaluate_model = mock.Mock(return_value=loss)
                with self.assertRaises(namespace["NumericalIntegrityError"]):
                    namespace["record_evaluation"](trainer, None)
                self.assertEqual(trainer.evaluations, [])
                trainer.save_checkpoint.assert_not_called()
                namespace["emit"].assert_not_called()

        trainer.evaluate_model = mock.Mock(return_value=1.0)
        namespace["record_evaluation"](trainer, None)
        trainer.save_checkpoint.assert_called_once_with()
        self.assertEqual(trainer.evaluations[0]["metrics"]["heldout_loss"], 1.0)

    def test_best_evaluated_checkpoint_is_retained(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(
                    root,
                    2,
                    evaluations=[
                        evaluation(1, 0.4),
                        evaluation(2, 1.1),
                        evaluation(3, 0.9),
                        evaluation(4, 0.8),
                        evaluation(5, 0.7),
                    ],
                )
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(
                    remaining,
                    ["step-00000001", "step-00000004", "step-00000005"],
                )
                self.assertEqual([event["step"] for event in events], [2, 3])
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [1, 4, 5])

    def test_previous_newest_is_retained_for_one_save_cycle(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 1)
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(remaining, ["step-00000004", "step-00000005"])
                self.assertEqual([event["step"] for event in events], [1, 2, 3])
                make_checkpoints(root, [6])
                trainer.step_number = 6
                trainer.checkpoints.append({"step": 6})
                events.clear()
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(remaining, ["step-00000005", "step-00000006"])
                self.assertEqual([event["step"] for event in events], [4])

    def test_rmtree_failure_keeps_metadata_consistent(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                namespace = load_prune_namespace(worker_path, events)
                prune = namespace["prune_checkpoints"]
                trainer = FakeTrainer(root, 2)
                with mock.patch("shutil.rmtree", side_effect=OSError("device busy")):
                    prune(trainer)
                checkpoint_root = os.path.join(root, "checkpoints")
                remaining = sorted(name for name in os.listdir(checkpoint_root) if name.startswith("step-"))
                trash = sorted(name for name in os.listdir(checkpoint_root) if name.startswith(".pruning-"))
                self.assertEqual(remaining, ["step-00000004", "step-00000005"])
                self.assertEqual(
                    trash,
                    [f".pruning-1-{os.getpid()}", f".pruning-2-{os.getpid()}", f".pruning-3-{os.getpid()}"],
                )
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [4, 5])
                pruned = [event for event in events if event["kind"] == "checkpoint_pruned"]
                logs = [event for event in events if event["kind"] == "log"]
                self.assertEqual([event["step"] for event in pruned], [1, 2, 3])
                self.assertEqual(len(logs), 3)
                self.assertTrue(all("pruned directory could not be removed" in event["message"] for event in logs))

    def test_rename_failure_keeps_metadata_and_directories(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                prune = load_prune_namespace(worker_path, events)["prune_checkpoints"]
                trainer = FakeTrainer(root, 2)
                with mock.patch("os.rename", side_effect=OSError("rename denied")):
                    prune(trainer)
                self.assertEqual(len(os.listdir(os.path.join(root, "checkpoints"))), 5)
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [1, 2, 3, 4, 5])
                self.assertEqual([event["kind"] for event in events], ["log", "log", "log"])
                self.assertTrue(all("could not be pruned" in event["message"] for event in events))

    def test_sweep_removes_leftover_trash_directories(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1])
                checkpoint_root = os.path.join(root, "checkpoints")
                for name in (".pruning-2-123", "step-00000003.tmp-456"):
                    os.makedirs(os.path.join(checkpoint_root, name))
                keep = os.path.join(checkpoint_root, ".pruning-not-a-directory")
                with open(keep, "wb") as file:
                    file.write(b"keep")
                load_sweep(worker_path)(root)
                self.assertEqual(
                    sorted(os.listdir(checkpoint_root)),
                    [".pruning-not-a-directory", "step-00000001"],
                )

    def test_save_renames_before_pruning(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                method = trainer_method(worker_path, "save_checkpoint")
                calls = {}
                for node in ast.walk(method):
                    if not isinstance(node, ast.Call):
                        continue
                    if isinstance(node.func, ast.Name):
                        calls.setdefault(node.func.id, []).append(node.lineno)
                    elif isinstance(node.func, ast.Attribute):
                        calls.setdefault(node.func.attr, []).append(node.lineno)
                self.assertIn("commit_directory", calls)
                self.assertIn("prune_checkpoints", calls)
                report_line = min(calls.get("report_checkpoint", []) + calls.get("emit", []))
                self.assertLess(max(calls["commit_directory"]), min(calls["prune_checkpoints"]))
                self.assertLess(report_line, min(calls["prune_checkpoints"]))

    def test_two_rank_distributed_prune_always_reaches_broadcast(self):
        worker_path = PYTORCH_WORKER_PATH
        root = self.temp_root()
        make_checkpoints(root, [1, 2, 3, 4, 5])

        class FailingListdirOs:
            def __getattr__(self, name):
                return getattr(os, name)

            def listdir(self, path):
                raise OSError("injected rank 0 listing failure")

        class FakeDistributed:
            def __init__(self, source, barrier, mailbox):
                self.source = source
                self.barrier = barrier
                self.mailbox = mailbox

            def broadcast_object_list(self, values, src=0, device=None):
                if self.source:
                    self.mailbox["values"] = values[0]
                self.barrier.wait(timeout=5)
                if not self.source:
                    values[0] = self.mailbox["values"]

        # Two threads model the two ranks. If rank 0's listing failure skipped
        # the broadcast, rank 1 would stay in the barrier until timeout.
        barrier = threading.Barrier(2)
        mailbox = {}
        results = []
        errors = []

        def run_rank(source, namespace_overrides):
            try:
                events_for_rank = []
                namespace = load_prune_namespace(worker_path, events_for_rank, **namespace_overrides)
                trainer = FakeTrainer(root, 2, distributed=True, device="cpu")
                namespace["prune_checkpoints"](trainer)
                results.append((source, trainer, events_for_rank))
            except BaseException as error:  # noqa: BLE001
                errors.append(error)

        fake_torch_rank0 = type("FakeTorch", (), {"distributed": FakeDistributed(True, barrier, mailbox)})()
        fake_torch_rank1 = type("FakeTorch", (), {"distributed": FakeDistributed(False, barrier, mailbox)})()
        threads = [
            threading.Thread(
                target=run_rank,
                args=(True, {"os": FailingListdirOs(), "torch": fake_torch_rank0, "IS_PRIMARY": True}),
            ),
            threading.Thread(
                target=run_rank,
                args=(False, {"torch": fake_torch_rank1, "IS_PRIMARY": False}),
            ),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        rank0 = next(item for item in results if item[0])
        self.assertTrue(any(event["kind"] == "log" and "checkpoint pruning failed" in event["message"] for event in rank0[2]))
        self.assertEqual([checkpoint["step"] for checkpoint in rank0[1].checkpoints], [1, 2, 3, 4, 5])


if __name__ == "__main__":
    unittest.main()
