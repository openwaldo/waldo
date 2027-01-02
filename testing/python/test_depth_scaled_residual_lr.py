# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and checkpoint-resume tests for depth-matched residual LR scaling."""

import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTORCH_MODEL_PATH = REPO_ROOT / "internal" / "pytorchruntime" / "model.py"
PYTORCH_WORKER_PATH = REPO_ROOT / "internal" / "training" / "workers" / "pytorch.py"
MLX_WORKER_PATH = REPO_ROOT / "internal" / "training" / "workers" / "mlx.py"


def _load_pytorch_worker():
    import ast
    import types

    module = types.ModuleType("waldo_pytorch_worker_reslr")
    module.__file__ = str(PYTORCH_WORKER_PATH)
    # Match Go adapter embedding: shared pytorchruntime/model.py precedes workers/pytorch.py,
    # excluding the trailing CLI `try: run()` entrypoint.
    model_src = PYTORCH_MODEL_PATH.read_text(encoding="utf-8")
    worker_src = PYTORCH_WORKER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(worker_src, filename=str(PYTORCH_WORKER_PATH))
    if isinstance(tree.body[-1], ast.Try):
        tree.body = tree.body[:-1]
    exec(compile(model_src, str(PYTORCH_MODEL_PATH), "exec"), module.__dict__)
    exec(compile(tree, str(PYTORCH_WORKER_PATH), "exec"), module.__dict__)
    return module


def _architecture(initialization="depth-scaled", layers=2, hidden=16, intermediate=40, tie=True):
    return {
        "family": "decoder-transformer",
        "context_tokens": 32,
        "vocabulary_size": 259,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "layers": layers,
        "attention_heads": 4,
        "key_value_heads": 2,
        "tie_embeddings": tie,
        "parameter_dtype": "float32",
        "dropout": 0.0,
        "qk_normalization": False,
        "initialization": initialization,
        "tokenizer": {"name": "byte", "revision": "builtin-byte-schema-1"},
    }


def _begin_payload(
    arch,
    *,
    optimizer_name="adamw",
    residual_lr_scale="",
    steps=4,
    lr=1e-2,
    seed=101,
    run_id="run-reslr-1",
    resume=None,
):
    arch_sha = hashlib.sha256(json.dumps(arch, sort_keys=True).encode("utf-8")).hexdigest()
    opt = {
        "name": optimizer_name,
        "weight_decay": 0.0,
        "beta1": 0.9,
        "beta2": 0.95,
        "epsilon": 1e-8,
    }
    if residual_lr_scale:
        opt["residual_lr_scale"] = residual_lr_scale
    payload = {
        "kind": "begin",
        "schema": 1,
        "model_id": "model-reslr-test",
        "run_id": run_id,
        "architecture_sha256": arch_sha,
        "architecture": arch,
        "tokenizer": {
            "name": "byte",
            "revision": "builtin-byte-schema-1",
            "vocabulary_size": arch["vocabulary_size"],
            "pad_id": 0,
            "bos_id": 1,
            "eos_id": 2,
        },
        "parameters": {
            "steps": steps,
            "batch_size": 2,
            "gradient_accumulation_steps": 1,
            "sequence_length": 12,
            "learning_rate": lr,
            "seed": seed,
            "compute_precision": "float32",
            "activation_checkpointing": False,
            "compile": False,
            "checkpoint_every": 1,
            "evaluate_every": 0,
            "optimizer": opt,
            "schedule": {
                "name": "cosine",
                "warmup_steps": 1,
                "warmdown_steps": 0,
                "minimum_rate_ratio": 0.1,
            },
        },
    }
    if resume is not None:
        payload["resume"] = resume
    return payload


def _records(count=40):
    return [
        {"corpus": "unit", "text": f"rec {idx:02d} abc"}
        for idx in range(count)
    ]


class DepthScaledResidualLRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.worker = _load_pytorch_worker() if torch is not None else None

    def test_worker_revisions_match_go_adapters(self):
        pt_go = (REPO_ROOT / "internal" / "training" / "pytorch.go").read_text(encoding="utf-8")
        tt_go = (REPO_ROOT / "internal" / "training" / "torchtitan.go").read_text(encoding="utf-8")
        mlx_go = (REPO_ROOT / "internal" / "training" / "mlx.go").read_text(encoding="utf-8")
        pt_py = PYTORCH_WORKER_PATH.read_text(encoding="utf-8")
        mlx_py = MLX_WORKER_PATH.read_text(encoding="utf-8")

        pt_rev = re.search(r'PyTorchRevision\s*=\s*"([^"]+)"', pt_go).group(1)
        tt_rev = re.search(r'TorchTitanRevision\s*=\s*"([^"]+)"', tt_go).group(1)
        mlx_rev = re.search(r'MLXRevision\s*=\s*"([^"]+)"', mlx_go).group(1)

        self.assertIn(f'WORKER_REVISION = "{pt_rev}"', pt_py)
        self.assertIn(f'TORCHTITAN_REVISION = "{tt_rev}"', pt_py)
        self.assertIn(f'WORKER_REVISION = "{mlx_rev}"', mlx_py)
        if self.worker is not None:
            self.assertEqual(self.worker.WORKER_REVISION, pt_rev)
            self.assertEqual(self.worker.TORCHTITAN_REVISION, tt_rev)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_resolve_residual_lr_scale_defaults_and_overrides(self):
        w = self.worker
        arch_ds = _architecture("depth-scaled", layers=8)
        arch_norm = _architecture("normal", layers=8)
        expected = 1.0 / math.sqrt(16.0)

        self.assertAlmostEqual(w.resolve_residual_lr_scale(arch_ds, {}), expected, places=12)
        self.assertAlmostEqual(w.resolve_residual_lr_scale(arch_ds, {"residual_lr_scale": "depth-matched"}), expected, places=12)
        self.assertEqual(w.resolve_residual_lr_scale(arch_ds, {"residual_lr_scale": "none"}), 1.0)
        self.assertEqual(w.resolve_residual_lr_scale(arch_norm, {}), 1.0)
        self.assertAlmostEqual(w.resolve_residual_lr_scale(arch_norm, {"residual_lr_scale": "depth-matched"}), expected, places=12)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_fresh_depth_scaled_runs_scale_residual_group_lr_and_first_update(self):
        w = self.worker
        arch = _architecture("depth-scaled", layers=8, hidden=16, intermediate=40)
        expected_scale = 1.0 / math.sqrt(2.0 * 8)

        for opt_name in ("adamw", "muon-adamw"):
            with tempfile.TemporaryDirectory() as tmp:
                begin = _begin_payload(arch, optimizer_name=opt_name, steps=3, lr=1e-2)
                trainer = w.Trainer(begin, tmp, "runs/test", "cpu")
                scales = sorted({round(float(g["lr_scale"]), 8) for g in trainer.optimizer.param_groups})
                self.assertEqual(scales, sorted([round(expected_scale, 8), 1.0]))

                # Verify scheduled LR applies lr_scale on every step and o_proj first step is scaled down vs none.
                o_before = trainer.model.layers[0].attention.o_proj.weight.detach().clone()
                for rec in _records(24):
                    trainer.add_record(rec)
                    if trainer.step_number >= 2:
                        break
                self.assertGreaterEqual(trainer.step_number, 2)
                scheduled_base = trainer.learning_rate(trainer.step_number)
                for group in trainer.optimizer.param_groups:
                    self.assertAlmostEqual(group["lr"], scheduled_base * float(group["lr_scale"]), places=12)
                o_delta_matched = float((trainer.model.layers[0].attention.o_proj.weight.detach() - o_before).abs().max().item())

            with tempfile.TemporaryDirectory() as tmp_none:
                begin_none = _begin_payload(arch, optimizer_name=opt_name, residual_lr_scale="none", steps=3, lr=1e-2)
                trainer_none = w.Trainer(begin_none, tmp_none, "runs/test", "cpu")
                o_before_none = trainer_none.model.layers[0].attention.o_proj.weight.detach().clone()
                for rec in _records(24):
                    trainer_none.add_record(rec)
                    if trainer_none.step_number >= 2:
                        break
                o_delta_none = float((trainer_none.model.layers[0].attention.o_proj.weight.detach() - o_before_none).abs().max().item())

            self.assertGreater(o_delta_none, 0.0)
            self.assertLess(o_delta_matched, o_delta_none * 0.5)

    def _run_legacy_flat_checkpoint_two_restore_parity(self, optimizer_name):
        """Simulate pre-fix flat depth-scaled checkpoint resumed twice with omitted residual_lr_scale."""
        w = self.worker
        arch = _architecture("depth-scaled", layers=2, hidden=16, intermediate=40)
        recs = _records(16)

        # Reference uninterrupted legacy flat-LR run (`residual_lr_scale="none"` produces the exact legacy flat layout).
        with tempfile.TemporaryDirectory() as ref_dir:
            ref_begin = _begin_payload(arch, optimizer_name=optimizer_name, residual_lr_scale="none", steps=3, lr=1e-2)
            ref = w.Trainer(ref_begin, ref_dir, "runs/ref", "cpu")
            for rec in recs:
                ref.add_record(rec)
                if ref.step_number >= 3:
                    break
            self.assertEqual(ref.step_number, 3)
            ref_weights = {k: v.detach().cpu().clone() for k, v in ref.model.state_dict().items()}

        # Interrupted run: step 1 saved under legacy flat layout, then resumed at step 1 -> 2 and step 2 -> 3
        # with `residual_lr_scale` omitted (the exact scenario raised in PR #59 review).
        def _ckpt_paths(root_dir, ckpt_obj, prefix):
            out = []
            for art in ckpt_obj["artifacts"]:
                rel = art["path"]
                if rel.startswith(prefix + "/"):
                    rel = rel[len(prefix) + 1 :]
                out.append(os.path.join(root_dir, rel))
            return out

        with tempfile.TemporaryDirectory() as work_dir:
            b1 = _begin_payload(arch, optimizer_name=optimizer_name, residual_lr_scale="none", steps=3, lr=1e-2)
            t1 = w.Trainer(b1, work_dir, "runs/res", "cpu")
            for rec in recs:
                t1.add_record(rec)
                if t1.step_number >= 1:
                    break
            self.assertEqual(t1.step_number, 1)
            ckpt1 = t1.checkpoints[-1]
            self.assertEqual(ckpt1["step"], 1)

            # First restore with omitted residual_lr_scale must detect legacy flat layout and stay flat.
            resume1 = {
                "step": ckpt1["step"],
                "tokens": ckpt1["tokens"],
                "checkpoint": ckpt1,
                "checkpoints": list(t1.checkpoints),
                "paths": _ckpt_paths(work_dir, ckpt1, "runs/res"),
            }
            b2 = _begin_payload(arch, optimizer_name=optimizer_name, residual_lr_scale="", steps=3, lr=1e-2, resume=resume1)
            t2 = w.Trainer(b2, work_dir, "runs/res", "cpu")
            self.assertEqual(t2.residual_lr_scale_factor, 1.0)
            for rec in recs:
                t2.add_record(rec)
                if t2.step_number >= 2:
                    break
            self.assertEqual(t2.step_number, 2)
            ckpt2 = t2.checkpoints[-1]
            self.assertEqual(ckpt2["step"], 2)

            # Second restore with omitted residual_lr_scale must remain bit-identical through step 3.
            resume2 = {
                "step": ckpt2["step"],
                "tokens": ckpt2["tokens"],
                "checkpoint": ckpt2,
                "checkpoints": list(t2.checkpoints),
                "paths": _ckpt_paths(work_dir, ckpt2, "runs/res"),
            }
            b3 = _begin_payload(arch, optimizer_name=optimizer_name, residual_lr_scale="", steps=3, lr=1e-2, resume=resume2)
            t3 = w.Trainer(b3, work_dir, "runs/res", "cpu")
            self.assertEqual(t3.residual_lr_scale_factor, 1.0)
            for rec in recs:
                t3.add_record(rec)
                if t3.step_number >= 3:
                    break
            self.assertEqual(t3.step_number, 3)

            for k, ref_tensor in ref_weights.items():
                self.assertTrue(
                    torch.equal(t3.model.state_dict()[k].detach().cpu(), ref_tensor),
                    f"{optimizer_name} mismatch on {k} after two legacy checkpoint restores",
                )

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_legacy_depth_scaled_checkpoint_resume_adamw_bit_identical(self):
        self._run_legacy_flat_checkpoint_two_restore_parity("adamw")

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_legacy_depth_scaled_checkpoint_resume_muon_adamw_bit_identical(self):
        self._run_legacy_flat_checkpoint_two_restore_parity("muon-adamw")

    def test_mlx_legacy_flat_optimizer_state_detection_source(self):
        src = MLX_WORKER_PATH.read_text(encoding="utf-8")
        ns = {"math": math}
        exec(
            "\n".join(
                [
                    re.search(r"RESIDUAL_OUT_SUFFIXES = \(.*?\)", src, re.S).group(0),
                    re.search(r"def is_residual_output_path\(.*?\n    return [^\n]+", src, re.S).group(0),
                    re.search(r"def resolve_residual_lr_scale\(.*?\n    return 1\.0", src, re.S).group(0),
                    re.search(r"def is_legacy_mlx_flat_optimizer_state\(.*?\n    return [^\n]+", src, re.S).group(0),
                ]
            ),
            ns,
        )
        self.assertTrue(ns["is_legacy_mlx_flat_optimizer_state"]({"step": 1, "layers": []}))
        self.assertFalse(ns["is_legacy_mlx_flat_optimizer_state"]({"base": {"step": 1}, "residual": {"step": 1}}))
        self.assertAlmostEqual(ns["resolve_residual_lr_scale"]({"initialization": "depth-scaled", "layers": 8}, {}), 0.25)
        self.assertEqual(ns["resolve_residual_lr_scale"]({"initialization": "depth-scaled", "layers": 8}, {"residual_lr_scale": "none"}), 1.0)
        self.assertTrue(ns["is_residual_output_path"]("layers.0.attention.o_proj.weight"))
        self.assertTrue(ns["is_residual_output_path"]("layers.0.feed_forward.down.weight"))
        self.assertFalse(ns["is_residual_output_path"]("layers.0.attention.q_proj.weight"))


if __name__ == "__main__":
    unittest.main()
