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

    def test_legacy_depth_scaled_checkpoint_resume_two_restores_bit_identical(self):
        """Legacy c07ed8a depth-scaled checkpoints (flat LR, omitted residual_lr_scale) must resume bit-identically across two restores."""
        trainer_ns = load_ast_subset(
            PYTORCH_WORKER_PATH,
            {
                "DEPTH_SCALED_INITS",
                "RESIDUAL_OUT_SUFFIXES",
                "is_residual_output_param",
                "resolve_residual_lr_scale",
                "build_optimizer_param_groups",
                "zeropower_via_newton_schulz5",
                "MuonAdamW",
                "Trainer",
            },
            {
                "math": math,
                "torch": torch,
                "nn": torch.nn,
                "F": torch.nn.functional,
                "Optional": __import__("typing").Optional,
            },
        )
        TrainerCls = trainer_ns["Trainer"]
        arch = {
            "vocabulary_size": 259,
            "hidden_size": 16,
            "intermediate_size": 40,
            "layers": 2,
            "attention_heads": 4,
            "key_value_heads": 2,
            "dropout": 0.0,
            "tie_embeddings": True,
            "qk_normalization": False,
            "initialization": "depth-scaled",
        }
        decoder_cls = self.shared_ns["WALDO_SHARED_DECODER_LM"]
        lrs = [1e-3, 8e-4, 6e-4]
        batches = [
            (torch.randint(0, 259, (2, 8), generator=torch.Generator().manual_seed(10 + s)),
             torch.randint(0, 259, (2, 8), generator=torch.Generator().manual_seed(20 + s)))
            for s in range(3)
        ]

        for opt_name in ("adamw", "muon-adamw"):
            with self.subTest(optimizer=opt_name):
                opt_params = {
                    "name": opt_name,
                    "beta1": 0.9,
                    "beta2": 0.95,
                    "epsilon": 1e-8,
                    "weight_decay": 0.1,
                }

                def make_legacy_opt(model):
                    if opt_name == "muon-adamw":
                        mats = [p for n, p in model.named_parameters() if p.ndim == 2 and "embedding" not in n and "output" not in n]
                        adams = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "embedding" not in n and "output" not in n)]
                        opt = trainer_ns["MuonAdamW"](mats, adams, lr=lrs[0], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
                        for g in opt.param_groups:
                            g.pop("lr_scale", None)
                        return opt
                    return torch.optim.AdamW(model.parameters(), lr=lrs[0], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

                def run_step(model, opt, step_idx):
                    x, y = batches[step_idx]
                    for g in opt.param_groups:
                        g["lr"] = lrs[step_idx] * g.get("lr_scale", 1.0)
                    opt.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 259), y.reshape(-1))
                    loss.backward()
                    opt.step()

                # 1. Uninterrupted 3-step legacy flat-LR reference
                torch.manual_seed(101)
                ref_model = decoder_cls(arch)
                ref_model.initialize()
                ref_opt = make_legacy_opt(ref_model)
                for s in range(3):
                    run_step(ref_model, ref_opt, s)

                # 2. Save step-1 legacy c07ed8a checkpoint
                torch.manual_seed(101)
                leg_model = decoder_cls(arch)
                leg_model.initialize()
                leg_opt = make_legacy_opt(leg_model)
                run_step(leg_model, leg_opt, 0)
                ckpt1_model = {k: v.detach().clone() for k, v in leg_model.state_dict().items()}
                ckpt1_opt = {
                    "state": {k: {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()} for k, v in leg_opt.state_dict()["state"].items()},
                    "param_groups": [dict(g) for g in leg_opt.state_dict()["param_groups"]],
                }

                # 3. Restore #1 on PR #59 trainer (which defaults to depth-matched residual_lr_scale=0.5)
                def make_pr59_trainer(weights_sd, opt_sd):
                    tr = object.__new__(TrainerCls)
                    tr.architecture = arch
                    tr.parameters = {"learning_rate": lrs[0], "optimizer": dict(opt_params)}
                    tr.distributed = False
                    tr.parallelism_strategy = "data-parallel"
                    tr.model = decoder_cls(arch)
                    tr.model.load_state_dict(weights_sd)
                    tr.residual_lr_scale_factor = trainer_ns["resolve_residual_lr_scale"](arch, opt_params)
                    self.assertAlmostEqual(tr.residual_lr_scale_factor, 0.5, places=6)
                    tr.optimizer = tr._build_optimizer(tr.residual_lr_scale_factor)
                    tr._adapt_optimizer_for_legacy_checkpoint(opt_sd)
                    self.assertEqual(tr.residual_lr_scale_factor, 1.0)
                    tr.optimizer.load_state_dict(opt_sd)
                    return tr

                tr1 = make_pr59_trainer(ckpt1_model, ckpt1_opt)
                run_step(tr1.model, tr1.optimizer, 1)

                # 4. Save step-2 checkpoint and restore a SECOND time -> step 3
                ckpt2_model = {k: v.detach().clone() for k, v in tr1.model.state_dict().items()}
                ckpt2_opt = {
                    "state": {k: {sk: (sv.clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()} for k, v in tr1.optimizer.state_dict()["state"].items()},
                    "param_groups": [dict(g) for g in tr1.optimizer.state_dict()["param_groups"]],
                }
                tr2 = make_pr59_trainer(ckpt2_model, ckpt2_opt)
                run_step(tr2.model, tr2.optimizer, 2)

                for (n_ref, p_ref), (n_res, p_res) in zip(ref_model.named_parameters(), tr2.model.named_parameters()):
                    self.assertEqual(n_ref, n_res)
                    self.assertTrue(torch.equal(p_ref, p_res), f"{opt_name}: mismatch on {n_ref} after two restores")

    def test_mlx_shared_model_and_legacy_optimizer_detection(self):
        mlx_shared_path = os.path.join(REPO_ROOT, "internal", "mlxruntime", "model.py")
        with open(mlx_shared_path, encoding="utf-8") as stream:
            mlx_shared = stream.read()
        self.assertIn("def stiefel_matrix_mlx", mlx_shared)
        self.assertIn("def orthogonalize_swiglu_up_vs_gate_mlx", mlx_shared)
        self.assertIn('"stiefel-depth-scaled"', mlx_shared)
        self.assertIn('"axial-crystal"', mlx_shared)
        self.assertIn("WALDO_SHARED_DECODER_LM = DecoderLM", mlx_shared)

        mlx_ns = load_ast_subset(
            MLX_WORKER_PATH,
            {"is_legacy_mlx_flat_optimizer_state"},
            {},
        )
        detect = mlx_ns["is_legacy_mlx_flat_optimizer_state"]
        self.assertTrue(detect({"step": 1, "learning_rate": 1e-3, "state": {"embedding": {}}}))
        self.assertFalse(detect({"base": {"step": 1}, "residual": {"step": 1}}))


if __name__ == "__main__":
    unittest.main()
