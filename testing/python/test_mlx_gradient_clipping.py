# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

# internal/training/workers/mlx.py needs mlx and blocks on stdin, so this pulls
# the clipping rule out of the source via ast and runs it with only the
# standard library.

import ast
import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MLX_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "mlx.py")


class GradientClippingTest(unittest.TestCase):
    """max_grad_norm scales an update's gradients down to it, as PyTorch's clip_grad_norm_ does."""

    def setUp(self):
        with open(MLX_WORKER_PATH, encoding="utf-8") as source_file:
            tree = ast.parse(source_file.read(), filename=MLX_WORKER_PATH)
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "clip_scale"]
        module_ast = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(module_ast)
        namespace = {}
        exec(compile(module_ast, MLX_WORKER_PATH, "exec"), namespace)
        self.clip_scale = namespace["clip_scale"]

    def test_unset_never_scales(self):
        self.assertEqual(self.clip_scale(1e9, None), 1.0)

    def test_a_norm_below_the_limit_is_left_alone(self):
        self.assertEqual(self.clip_scale(0.5, 1.0), 1.0)
        self.assertAlmostEqual(self.clip_scale(1.0, 1.0), 1.0, places=5)

    def test_a_norm_above_the_limit_scales_to_it(self):
        # clip_grad_norm_'s coefficient: max_norm / (norm + 1e-6)
        self.assertAlmostEqual(self.clip_scale(4.0, 1.0), 1.0 / (4.0 + 1e-6))
        self.assertAlmostEqual(4.0 * self.clip_scale(4.0, 1.0), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
