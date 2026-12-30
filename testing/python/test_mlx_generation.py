# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

import ast
import random
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, call


def chat_worker():
    # Load just Generator. The worker imports MLX and reads stdin at module scope.
    path = Path(__file__).resolve().parents[2] / "internal/inference/workers/mlx.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Generator"]
    mx = Mock()
    mx.array.side_effect = lambda rows, dtype: rows[0]
    emit = Mock()
    env = dict(mx=mx, emit=emit, time=time, random=random, throttle=Mock(),
               sample=lambda logits, *args: logits)
    exec(compile(tree, str(path), "exec"), env)
    generator = env["Generator"]
    worker = generator.__new__(generator)
    worker.context_tokens = 8
    worker.byte_tokenizer = False
    worker.pad_id, worker.bos_id, worker.eos_id = 0, 1, 2
    worker.model = Mock()
    return worker, emit


class MLXGenerationTest(unittest.TestCase):
    def test_hidden_tokens_advance_the_cache(self):
        worker, emit = chat_worker()
        prefixes = []

        def predict(inputs, cache=None):
            # Prompt -> PAD -> BOS -> visible token -> EOS.
            prefix = (cache or []) + inputs
            prefixes.append(prefix)
            logits = MagicMock()
            logits.__getitem__.return_value = {6: 0, 0: 1, 1: 7, 7: 2}[inputs[-1]]
            return logits, prefix

        worker.model.generate.side_effect = predict
        worker.generate(dict(token_ids=[6], max_tokens=4, temperature=0, top_p=1, seed=42))
        self.assertEqual(emit.call_args_list[:-1], [call("token", token_id=7)])
        self.assertEqual(emit.call_args.kwargs["finish_reason"], "eos")
        self.assertEqual(emit.call_args.kwargs["tokens"], 1)
        self.assertEqual(prefixes, [[6], [6, 0], [6, 0, 1], [6, 0, 1, 7]])

        # Crossing the context boundary must also include the hidden tokens.
        worker.context_tokens = 2
        prefixes.clear()
        worker.generate(dict(token_ids=[6], max_tokens=3, temperature=0, top_p=1, seed=42))
        self.assertEqual(prefixes, [[6], [6, 0], [0, 1]])
        self.assertEqual(emit.call_args.kwargs["finish_reason"], "max_tokens")
