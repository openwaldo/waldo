# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

"""Exercise the two stdin-driven workers without importing MLX or PyTorch."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


def worker_methods(backend):
    path = Path(__file__).resolve().parents[2] / "internal/training/workers" / (backend + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trainer")
    methods = [node for node in trainer.body if isinstance(node, ast.FunctionDef)
               and node.name in ("add_record", "add_evaluation_record")]
    namespace = {}
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class RecordWindowsTest(unittest.TestCase):
    def test_training_carries_overlap_masks_and_corpora_across_records(self):
        for backend in ("mlx", "pytorch"):
            with self.subTest(backend=backend):
                add = worker_methods(backend)["add_record"]
                windows = []
                trainer = SimpleNamespace(
                    sequence_length=3, step_number=0, target_steps=2,
                    tokenizer=SimpleNamespace(encode_record=lambda record: record["tokens"]),
                    token_buffer=[], loss_buffer=[], corpus_buffer=[],
                )

                def collect(tokens, mask, corpora):
                    windows.append((tokens, mask, corpora))
                    trainer.step_number += 1

                trainer.add_sequence = collect
                add(trainer, dict(tokens=[10, 11], corpus="a"))
                add(trainer, dict(tokens=list(range(12, 21)), corpus="b",
                                  loss_mask=[False, True, False] * 3))
                self.assertEqual(windows, [
                    ([10, 11, 12, 13], [True, False, True], ["a", "b", "b"]),
                    ([13, 14, 15, 16], [False, False, True], ["b", "b", "b"]),
                ])
                self.assertEqual(trainer.token_buffer, [16, 17, 18, 19, 20])
                self.assertEqual(trainer.loss_buffer, [True, False, False, True, False])
                self.assertEqual(trainer.corpus_buffer, ["b"] * 5)

    def test_evaluation_pads_tail_and_preserves_record_for_reuse(self):
        for backend in ("mlx", "pytorch"):
            with self.subTest(backend=backend):
                add = worker_methods(backend)["add_evaluation_record"]
                trainer = SimpleNamespace(
                    sequence_length=3, evaluation_record_count=0, evaluation_token_targets=0,
                    tokenizer=SimpleNamespace(pad_id=0, encode_record=lambda record: [10, 11, 12, 13, 14]),
                    evaluation_sequences=[],
                )
                record = dict(loss_mask=[False, True, False, True, True])
                add(trainer, record)
                add(trainer, record)
                self.assertEqual(trainer.evaluation_token_targets, 6)
                self.assertEqual(trainer.evaluation_sequences, [
                    ([10, 11, 12, 13], [1.0, 0.0, 1.0]),
                    ([13, 14, 0, 0], [1.0, 0.0, 0.0]),
                ] * 2)
                add(trainer, {})
                self.assertEqual(trainer.evaluation_token_targets, 10)
                self.assertEqual(trainer.evaluation_sequences[-2][1], [1.0, 1.0, 1.0])
                self.assertEqual(trainer.evaluation_sequences[-1][1], [1.0, 0.0, 0.0])
                with self.assertRaisesRegex(ValueError, "loss_mask"):
                    add(trainer, dict(loss_mask=[True]))


if __name__ == "__main__":
    unittest.main()
