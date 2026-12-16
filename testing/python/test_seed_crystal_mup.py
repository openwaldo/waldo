# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import math
import os
import unittest

try:
    import torch
except ImportError:
    torch = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARED_MODEL_PATH = os.path.join(REPO_ROOT, "internal", "pytorchruntime", "model.py")
PYTORCH_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "pytorch.py")
MLX_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "mlx.py")


def load_ast_subset(path, names, base_namespace, skip_aliases=True):
    with open(path, encoding="utf-8") as stream:
        tree = ast.parse(stream.read(), filename=path)
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign):
            if skip_aliases and isinstance(node.value, ast.Name) and node.value.id.startswith("WALDO_SHARED_"):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    body.append(node)
                    break
    module = ast.Module(body=body, type_ignores=[])
    namespace = dict(base_namespace)
    exec(compile(module, path, "exec"), namespace)
    return namespace


class SeedCrystalWorkerLogicTest(unittest.TestCase):
    def setUp(self):
        self.pt_logic = load_ast_subset(
            PYTORCH_WORKER_PATH,
            {
                "RESIDUAL_OUT_SUFFIXES",
                "DEPTH_SCALED_INITS",
                "is_residual_output_param",
                "resolve_residual_lr_scale",
                "build_optimizer_param_groups",
            },
            {"math": math},
        )
        self.mlx_logic = load_ast_subset(
            MLX_WORKER_PATH,
            {
                "RESIDUAL_OUT_SUFFIXES",
                "DEPTH_SCALED_INITS",
                "is_residual_output_path",
                "resolve_residual_lr_scale",
            },
            {"math": math},
        )

    def test_residual_lr_scale_resolution_parity(self):
        for logic, label in ((self.pt_logic, "pytorch"), (self.mlx_logic, "mlx")):
            resolve = logic["resolve_residual_lr_scale"]
            expected = 1.0 / math.sqrt(32.0)
            with self.subTest(worker=label):
                self.assertAlmostEqual(resolve({"layers": 16, "initialization": "normal"}, {}), 1.0)
                for init_mode in ("depth-scaled", "stiefel-depth-scaled", "axial-crystal"):
                    self.assertAlmostEqual(
                        resolve({"layers": 16, "initialization": init_mode}, {}),
                        expected,
                        places=12,
                    )
                    self.assertAlmostEqual(
                        resolve({"layers": 16, "initialization": init_mode}, {"residual_lr_scale": "none"}),
                        1.0,
                    )
                self.assertAlmostEqual(
                    resolve({"layers": 16, "initialization": "normal"}, {"residual_lr_scale": "depth-matched"}),
                    expected,
                    places=12,
                )

    def test_residual_output_suffix_matching(self):
        pt_match = self.pt_logic["is_residual_output_param"]
        mlx_match = self.mlx_logic["is_residual_output_path"]
        for name in (
            "layers.0.attention.o_proj.weight",
            "module.layers.3.attention.o_proj.weight",
            "layers.1.feed_forward.down.weight",
            "layers.2.feed_forward.experts_down",
        ):
            self.assertTrue(pt_match(name), name)
            self.assertTrue(mlx_match(name), name)
        for name in (
            "layers.0.attention.q_proj.weight",
            "layers.0.feed_forward.gate.weight",
            "layers.0.feed_forward.up.weight",
            "embedding.weight",
        ):
            self.assertFalse(pt_match(name), name)
            self.assertFalse(mlx_match(name), name)

    def test_adamw_and_muon_param_group_splitting(self):
        class FakeParam:
            def __init__(self, ndim):
                self.ndim = ndim

        named = [
            ("embedding.weight", FakeParam(2)),
            ("layers.0.attention.q_proj.weight", FakeParam(2)),
            ("layers.0.attention.o_proj.weight", FakeParam(2)),
            ("layers.0.feed_forward.down.weight", FakeParam(2)),
            ("norm.weight", FakeParam(1)),
        ]
        scale = 1.0 / math.sqrt(32.0)
        build = self.pt_logic["build_optimizer_param_groups"]

        adam_groups = build(
            named,
            1e-3,
            {"name": "adamw", "beta1": 0.9, "beta2": 0.95, "epsilon": 1e-8, "weight_decay": 0.1},
            scale,
        )
        self.assertEqual(len(adam_groups), 2)
        scales = {round(g["lr_scale"], 8): len(g["params"]) for g in adam_groups}
        self.assertEqual(scales, {1.0: 3, round(scale, 8): 2})

        muon_groups = build(
            named,
            1e-3,
            {"name": "muon-adamw", "beta1": 0.9, "beta2": 0.95, "epsilon": 1e-8, "weight_decay": 0.1},
            scale,
        )
        by_kind_scale = {(g["optimizer_kind"], round(g["lr_scale"], 8)): len(g["params"]) for g in muon_groups}
        self.assertEqual(
            by_kind_scale,
            {
                ("muon", 1.0): 1,
                ("muon", round(scale, 8)): 2,
                ("adamw", 1.0): 2,
            },
        )


@unittest.skipIf(torch is None, "PyTorch is not installed in this Python interpreter")
class SeedCrystalPyTorchGeometryTest(unittest.TestCase):
    def setUp(self):
        from torch import nn
        from torch.nn import functional
        from torch.utils.checkpoint import checkpoint

        base = {"math": math, "torch": torch, "nn": nn, "functional": functional, "checkpoint": checkpoint}
        self.shared_ns = load_ast_subset(
            SHARED_MODEL_PATH,
            {
                "stiefel_matrix",
                "orthogonalize_swiglu_up_vs_gate",
                "lowdin_decorrelate_experts",
                "RMSNorm",
                "rotate_half",
                "Attention",
                "FeedForward",
                "DecoderBlock",
                "DecoderLM",
                "WALDO_SHARED_DECODER_LM",
            },
            base,
            skip_aliases=False,
        )
        self.ns = load_ast_subset(
            PYTORCH_WORKER_PATH,
            {
                "RESIDUAL_OUT_SUFFIXES",
                "DEPTH_SCALED_INITS",
                "is_residual_output_param",
                "resolve_residual_lr_scale",
                "stiefel_matrix",
                "orthogonalize_swiglu_up_vs_gate",
                "lowdin_decorrelate_experts",
                "effective_spectral_rank",
                "mean_o_proj_effective_rank",
                "build_optimizer_param_groups",
                "RMSNorm",
                "rotate_half",
                "Attention",
                "FeedForward",
                "DecoderBlock",
                "DecoderLM",
                "zeropower_via_newton_schulz5",
                "MuonAdamW",
            },
            base,
        )

    def test_stiefel_and_axial_crystal_invariants_and_determinism(self):
        arch = {
            "vocabulary_size": 128,
            "hidden_size": 32,
            "intermediate_size": 64,
            "layers": 4,
            "attention_heads": 4,
            "key_value_heads": 2,
            "dropout": 0.0,
            "tie_embeddings": True,
            "qk_normalization": True,
            "initialization": "axial-crystal",
        }
        for label, decoder_cls in (
            ("shared_model.py", self.shared_ns["WALDO_SHARED_DECODER_LM"]),
            ("pytorch.py", self.ns["DecoderLM"]),
        ):
            with self.subTest(source=label):
                torch.manual_seed(101)
                m1 = decoder_cls(arch)
                m1.initialize()
                torch.manual_seed(101)
                m2 = decoder_cls(arch)
                m2.initialize()

                for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                    self.assertEqual(n1, n2)
                    self.assertTrue(torch.allclose(p1, p2, atol=0, rtol=0), f"non-deterministic init for {n1}")

                o_rank = self.ns["mean_o_proj_effective_rank"](m1.named_parameters())
                self.assertIsNotNone(o_rank)
                self.assertGreater(o_rank, 0.999)

                expected_res_std = 0.02 / math.sqrt(2 * arch["layers"])
                for layer in m1.layers:
                    o_rms = float(layer.attention.o_proj.weight.pow(2).mean().sqrt().item())
                    self.assertAlmostEqual(o_rms, expected_res_std, places=5)
                    up = layer.feed_forward.up.weight.float()
                    gate = layer.feed_forward.gate.weight.float()
                    cos = (up * gate).sum(dim=-1) / (up.norm(dim=-1) * gate.norm(dim=-1)).clamp_min(1e-12)
                    self.assertLess(float(cos.abs().mean().item()), 1e-5)

    def test_lowdin_decorrelate_experts_preserves_rms_and_orthogonality(self):
        torch.manual_seed(7)
        experts = torch.randn(8, 16, 16) * 0.02
        orig_rms = float(experts.pow(2).mean().sqrt().item())
        decorr = self.ns["lowdin_decorrelate_experts"](experts)
        new_rms = float(decorr.pow(2).mean().sqrt().item())
        self.assertAlmostEqual(new_rms, orig_rms, places=5)
        flat = decorr.reshape(8, -1)
        flat = flat / flat.norm(dim=-1, keepdim=True)
        gram = flat @ flat.T
        offdiag = (gram - torch.eye(8)).abs().max().item()
        self.assertLess(offdiag, 1e-4)


if __name__ == "__main__":
    unittest.main()
