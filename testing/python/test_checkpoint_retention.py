# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

# internal/training/workers/mlx.py and pytorch.py import mlx and torch, so this
# pulls Trainer.prune_checkpoints out of each source via ast and exercises it
# with only the standard library.

import ast
import os
import shutil
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER_PATHS = [
    os.path.join(REPO_ROOT, "internal", "training", "workers", "mlx.py"),
    os.path.join(REPO_ROOT, "internal", "training", "workers", "pytorch.py"),
]


def load_prune(worker_path, events):
    with open(worker_path, encoding="utf-8") as source_file:
        tree = ast.parse(source_file.read(), filename=worker_path)
    method = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Trainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "prune_checkpoints":
                    method = item
                    break
    if method is None:
        raise AssertionError(f"{worker_path} has no Trainer.prune_checkpoints")
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "os": os,
        "shutil": shutil,
        "IS_PRIMARY": True,
        "torch": None,
        "emit": lambda kind, **payload: events.append(payload.get("event")),
    }
    exec(compile(module, worker_path, "exec"), namespace)
    return namespace["prune_checkpoints"]


def make_checkpoints(root, steps):
    directories = {}
    for step in steps:
        path = os.path.join(root, "checkpoints", f"step-{step:08d}")
        os.makedirs(path)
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
    def __init__(self, root, keep, step_number=5, resume=None, checkpoints=None):
        self.artifact_directory = root
        self.parameters = {} if keep is None else {"keep_checkpoints": keep}
        self.step_number = step_number
        self.resume = resume
        self.distributed = False
        self.checkpoints = list(checkpoints) if checkpoints is not None else [{"step": step} for step in range(1, 6)]


class CheckpointRetentionTest(unittest.TestCase):
    """training.keep_checkpoints prunes old checkpoints after each save (openwaldo/waldo#66)."""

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
                prune = load_prune(worker_path, events)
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

    def test_default_keep_absent_or_zero_prunes_nothing(self):
        for worker_path in WORKER_PATHS:
            for keep in (None, 0):
                with self.subTest(worker=os.path.basename(worker_path), keep=keep):
                    root = self.temp_root()
                    make_checkpoints(root, [1, 2, 3, 4, 5])
                    events = []
                    prune = load_prune(worker_path, events)
                    trainer = FakeTrainer(root, keep)
                    prune(trainer)
                    self.assertEqual(len(os.listdir(os.path.join(root, "checkpoints"))), 5)
                    self.assertEqual(events, [])
                    self.assertEqual(len(trainer.checkpoints), 5)

    def test_resume_paths_are_never_pruned(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                resume_path = os.path.join(root, "checkpoints", "step-00000001", "model.safetensors")
                events = []
                prune = load_prune(worker_path, events)
                trainer = FakeTrainer(root, 2, resume={"paths": [resume_path]})
                prune(trainer)
                remaining = sorted(os.listdir(os.path.join(root, "checkpoints")))
                self.assertEqual(
                    remaining,
                    ["step-00000001", "step-00000004", "step-00000005"],
                )
                self.assertEqual([event["step"] for event in events], [2, 3])
                self.assertEqual([checkpoint["step"] for checkpoint in trainer.checkpoints], [1, 4, 5])

    def test_keep_at_least_the_count_prunes_nothing(self):
        for worker_path in WORKER_PATHS:
            with self.subTest(worker=os.path.basename(worker_path)):
                root = self.temp_root()
                make_checkpoints(root, [1, 2, 3, 4, 5])
                events = []
                prune = load_prune(worker_path, events)
                trainer = FakeTrainer(root, 5)
                prune(trainer)
                self.assertEqual(len(os.listdir(os.path.join(root, "checkpoints"))), 5)
                self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
