# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

import ast
import io
import math
import os
import unittest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
    from torch.utils.checkpoint import checkpoint
except ImportError:
    torch = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHARED_MODEL_PATH = os.path.join(REPO_ROOT, "internal", "pytorchruntime", "model.py")
PYTORCH_WORKER_PATH = os.path.join(REPO_ROOT, "internal", "training", "workers", "pytorch.py")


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


def tiny_architecture(tie_embeddings=False):
    return {
        "family": "decoder-transformer",
        "context_tokens": 64,
        "vocabulary_size": 131,
        "hidden_size": 32,
        "intermediate_size": 64,
        "layers": 2,
        "attention_heads": 4,
        "key_value_heads": 2,
        "dropout": 0.0,
        "tie_embeddings": tie_embeddings,
        "qk_normalization": True,
        "initialization": "depth-scaled",
        "parameter_dtype": "float32",
    }


@unittest.skipIf(torch is None, "PyTorch is not installed")
class NorMuonAndChunkedCETest(unittest.TestCase):
    def setUp(self):
        self.model_ns = load_ast_subset(
            SHARED_MODEL_PATH,
            {"RMSNorm", "rotate_half", "Attention", "FeedForward", "DecoderBlock", "DecoderLM"},
            {
                "math": math,
                "torch": torch,
                "nn": nn,
                "functional": functional,
                "checkpoint": checkpoint,
            },
        )
        self.opt_ns = load_ast_subset(
            PYTORCH_WORKER_PATH,
            {
                "POLAR_EXPRESS_COEFFS",
                "quantize_blockwise_int8",
                "dequantize_blockwise_int8",
                "polar_express_orthogonalize",
                "is_muon_matrix_param",
                "assert_no_hidden_adamw",
                "NorMuonAdamW",
            },
            {
                "math": math,
                "torch": torch,
                "nn": nn,
                "functional": functional,
            },
        )

    def _partition_params(self, model):
        is_muon = self.opt_ns["is_muon_matrix_param"]
        matrix_params, adam_decay, adam_nodecay = [], [], []
        seen = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if is_muon(name, param):
                matrix_params.append(param)
            elif param.ndim >= 2 and not any(key in name.lower() for key in ("embed", "tok_emb", "pos_emb", "engram")):
                adam_decay.append(param)
            else:
                adam_nodecay.append(param)
        return matrix_params, adam_decay, adam_nodecay

    def test_polar_express_orthogonalizes_2d_and_batched_3d_with_zero_slice_guard(self):
        polar = self.opt_ns["polar_express_orthogonalize"]
        torch.manual_seed(11)
        wide = torch.randn(16, 48)
        orth_wide = polar(wide)
        eye16 = torch.eye(16)
        self.assertLess((orth_wide @ orth_wide.mT - eye16).abs().max().item(), 0.20)
        self.assertAlmostEqual(orth_wide.norm().item(), math.sqrt(16.0), places=4)

        tall = torch.randn(48, 16)
        orth_tall = polar(tall)
        self.assertLess((orth_tall.mT @ orth_tall - eye16).abs().max().item(), 0.20)
        self.assertAlmostEqual(orth_tall.norm().item(), math.sqrt(16.0), places=4)

        experts = torch.randn(4, 24, 16)
        experts[2].zero_()
        orth_experts = polar(experts)
        self.assertEqual(orth_experts[2].abs().max().item(), 0.0)
        self.assertAlmostEqual(orth_experts[0].norm().item(), math.sqrt(16.0), places=4)

    def test_blockwise_int8_roundtrip_and_non_multiple_size(self):
        quant = self.opt_ns["quantize_blockwise_int8"]
        dequant = self.opt_ns["dequantize_blockwise_int8"]
        torch.manual_seed(23)
        tensor = torch.randn(37, 19) * 0.05
        q, scales, orig_n = quant(tensor, block_size=128)
        self.assertEqual(q.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(orig_n, tensor.numel())
        restored = dequant(q, scales, orig_n, tuple(tensor.shape))
        self.assertEqual(tuple(restored.shape), tuple(tensor.shape))
        max_rel_err = (restored - tensor).abs().max().item() / tensor.abs().max().item()
        self.assertLess(max_rel_err, 0.02)

    def test_normuon_8bit_saves_memory_matches_fp32_and_resumes_weights_only(self):
        DecoderLM = self.model_ns["DecoderLM"]
        NorMuonAdamW = self.opt_ns["NorMuonAdamW"]
        assert_no_hidden = self.opt_ns["assert_no_hidden_adamw"]

        torch.manual_seed(101)
        model_fp32 = DecoderLM(tiny_architecture(tie_embeddings=False))
        model_fp32.initialize()
        model_8bit = DecoderLM(tiny_architecture(tie_embeddings=False))
        model_8bit.load_state_dict(model_fp32.state_dict())

        opt_fp32 = NorMuonAdamW(
            *self._partition_params(model_fp32),
            lr=3e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            quantize_momentum_8bit=False,
        )
        opt_8bit = NorMuonAdamW(
            *self._partition_params(model_8bit),
            lr=3e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            quantize_momentum_8bit=True,
        )
        assert_no_hidden(model_fp32, opt_fp32)
        assert_no_hidden(model_8bit, opt_8bit)

        # Fail-closed guard must reject hidden matrices routed into AdamW.
        bad_opt = NorMuonAdamW([], list(model_fp32.parameters()), [], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        with self.assertRaises(RuntimeError):
            assert_no_hidden(model_fp32, bad_opt)

        torch.manual_seed(202)
        tokens = torch.randint(0, 131, (2, 17))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        mask = torch.ones_like(targets, dtype=torch.float32)

        losses_fp32, losses_8bit = [], []
        for _ in range(4):
            opt_fp32.zero_grad(set_to_none=True)
            loss_f = model_fp32(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=16) / mask.sum()
            loss_f.backward()
            opt_fp32.step()
            losses_fp32.append(float(loss_f.item()))

            opt_8bit.zero_grad(set_to_none=True)
            loss_q = model_8bit(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=16) / mask.sum()
            loss_q.backward()
            opt_8bit.step()
            losses_8bit.append(float(loss_q.item()))

        self.assertLess(losses_8bit[-1], losses_8bit[0])
        self.assertLess(abs(losses_8bit[-1] - losses_fp32[-1]), 0.05)

        # 8-bit NorMuon must materially shrink optimizer state on hidden matrices.
        hidden_bytes_fp32 = sum(
            v.numel() * v.element_size()
            for p in opt_fp32.param_groups[0]["params"]
            for v in opt_fp32.state[p].values()
            if isinstance(v, torch.Tensor)
        )
        hidden_bytes_8bit = sum(
            v.numel() * v.element_size()
            for p in opt_8bit.param_groups[0]["params"]
            for v in opt_8bit.state[p].values()
            if isinstance(v, torch.Tensor)
        )
        self.assertLess(hidden_bytes_8bit, hidden_bytes_fp32 * 0.45)

        # Checkpoint roundtrip with weights_only=True must preserve int8 state and step bit-identically.
        buffer = io.BytesIO()
        torch.save({"optimizer": opt_8bit.state_dict()}, buffer)
        buffer.seek(0)
        restored_payload = torch.load(buffer, map_location="cpu", weights_only=True)

        model_resumed = DecoderLM(tiny_architecture(tie_embeddings=False))
        model_resumed.load_state_dict(model_8bit.state_dict())
        opt_resumed = NorMuonAdamW(
            *self._partition_params(model_resumed),
            lr=3e-3,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01,
            quantize_momentum_8bit=True,
        )
        opt_resumed.load_state_dict(restored_payload["optimizer"])
        first_matrix_param = opt_resumed.param_groups[0]["params"][0]
        self.assertEqual(opt_resumed.state[first_matrix_param]["mom_q"].dtype, torch.int8)

        opt_8bit.zero_grad(set_to_none=True)
        (model_8bit(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=16) / mask.sum()).backward()
        opt_8bit.step()

        opt_resumed.zero_grad(set_to_none=True)
        (model_resumed(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=16) / mask.sum()).backward()
        opt_resumed.step()

        for (name, p_orig), (_, p_res) in zip(model_8bit.named_parameters(), model_resumed.named_parameters()):
            self.assertTrue(torch.equal(p_orig, p_res), f"resume diverged on parameter {name}")

    def test_chunked_cross_entropy_matches_full_logits_loss_and_gradients_tied_and_untied(self):
        DecoderLM = self.model_ns["DecoderLM"]
        for tie_embeddings in (False, True):
            torch.manual_seed(303 + int(tie_embeddings))
            model_full = DecoderLM(tiny_architecture(tie_embeddings=tie_embeddings))
            model_full.initialize()
            model_chunk = DecoderLM(tiny_architecture(tie_embeddings=tie_embeddings))
            model_chunk.load_state_dict(model_full.state_dict())

            tokens = torch.randint(0, 131, (3, 19))
            inputs, targets = tokens[:, :-1], tokens[:, 1:]
            mask = (torch.rand_like(targets, dtype=torch.float32) > 0.25).to(torch.float32)

            logits = model_full(inputs)
            full_losses = functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
            full_loss_sum = (full_losses.reshape_as(mask) * mask).sum()
            full_loss_sum.backward()

            # Use a chunk size that does not divide B*T (3*18 = 54, chunk = 13).
            chunk_loss_sum = model_chunk(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=13)
            chunk_loss_sum.backward()

            self.assertAlmostEqual(full_loss_sum.item(), chunk_loss_sum.item(), places=5)
            for (name, p_full), (_, p_chunk) in zip(model_full.named_parameters(), model_chunk.named_parameters()):
                self.assertIsNotNone(p_chunk.grad, f"missing gradient on {name}")
                diff = (p_full.grad - p_chunk.grad).abs().max().item()
                self.assertLess(diff, 1e-5, f"gradient mismatch on {name} (tie={tie_embeddings}): {diff}")

            # Verify no_grad evaluation parity as well.
            with torch.no_grad():
                eval_full = (
                    functional.cross_entropy(
                        model_full(inputs).float().reshape(-1, 131), targets.reshape(-1), reduction="none"
                    ).reshape_as(mask)
                    * mask
                ).sum()
                eval_chunk = model_chunk(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=13)
            self.assertAlmostEqual(eval_full.item(), eval_chunk.item(), places=5)


if __name__ == "__main__":
    unittest.main()
