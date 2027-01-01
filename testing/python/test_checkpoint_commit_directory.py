# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

# Extract commit_directory from both Python workers via AST so this test runs
# with only the standard library (no PyTorch or MLX required).

import ast
import os
import shutil
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKER_PATHS = {
    "pytorch": os.path.join(REPO_ROOT, "internal", "training", "workers", "pytorch.py"),
    "mlx": os.path.join(REPO_ROOT, "internal", "training", "workers", "mlx.py"),
}


def load_commit_directory(worker_path, os_module=os):
    with open(worker_path, encoding="utf-8") as source_file:
        tree = ast.parse(source_file.read(), filename=worker_path)
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "commit_directory"
    ]
    if len(body) != 1:
        raise AssertionError(f"expected one commit_directory in {worker_path}, found {len(body)}")
    module_ast = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    namespace = {"os": os_module, "shutil": shutil}
    exec(compile(module_ast, worker_path, "exec"), namespace)
    return namespace["commit_directory"]


class CommitDirectoryTest(unittest.TestCase):
    """commit_directory replaces orphaned uncommitted checkpoint directories on resume."""

    def test_fresh_commit_and_orphaned_directory_replacement(self):
        for label, worker_path in WORKER_PATHS.items():
            with self.subTest(worker=label):
                commit_directory = load_commit_directory(worker_path)
                root = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, root)

                # Fresh commit into non-existent destination.
                tmp1 = os.path.join(root, "step-00001500.tmp-1")
                dst = os.path.join(root, "step-00001500")
                os.makedirs(tmp1)
                with open(os.path.join(tmp1, "state.json"), "w", encoding="utf-8") as handle:
                    handle.write('{"attempt": 1}')
                commit_directory(tmp1, dst)
                self.assertFalse(os.path.exists(tmp1))
                with open(os.path.join(dst, "state.json"), encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), '{"attempt": 1}')

                # Simulated resume after an interrupt between os.replace and RUN.json persistence:
                # dst is already a non-empty directory; committing a fresh temporary dir must succeed.
                tmp2 = os.path.join(root, "step-00001500.tmp-2")
                os.makedirs(tmp2)
                with open(os.path.join(tmp2, "state.json"), "w", encoding="utf-8") as handle:
                    handle.write('{"attempt": 2}')
                commit_directory(tmp2, dst)
                self.assertFalse(os.path.exists(tmp2))
                with open(os.path.join(dst, "state.json"), encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), '{"attempt": 2}')
                self.assertEqual(os.listdir(root), ["step-00001500"])

    def test_restores_existing_directory_if_replace_fails(self):
        for label, worker_path in WORKER_PATHS.items():
            with self.subTest(worker=label):
                root = tempfile.mkdtemp()
                self.addCleanup(shutil.rmtree, root)
                dst = os.path.join(root, "step-00001500")
                tmp = os.path.join(root, "step-00001500.tmp-fail")
                os.makedirs(dst)
                os.makedirs(tmp)
                with open(os.path.join(dst, "state.json"), "w", encoding="utf-8") as handle:
                    handle.write('{"attempt": "original"}')
                with open(os.path.join(tmp, "state.json"), "w", encoding="utf-8") as handle:
                    handle.write('{"attempt": "replacement"}')

                real_replace = os.replace

                class FailingOS:
                    def __getattr__(self, name):
                        return getattr(os, name)

                    def replace(self, src, target):
                        if src == tmp and target == dst:
                            raise OSError("simulated rename failure")
                        return real_replace(src, target)

                commit_directory = load_commit_directory(worker_path, os_module=FailingOS())
                with self.assertRaises(OSError):
                    commit_directory(tmp, dst)
                with open(os.path.join(dst, "state.json"), encoding="utf-8") as handle:
                    self.assertEqual(handle.read(), '{"attempt": "original"}')


if __name__ == "__main__":
    unittest.main()
