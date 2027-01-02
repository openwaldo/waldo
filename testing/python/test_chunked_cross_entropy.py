# Copyright (c) 2026 OpenWALDO Project contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit, mixed-precision tolerance, DDP, FSDP2, and resume qualification for chunked cross-entropy."""

import ast
import contextlib
import copy
import hashlib
import json
import os
import re
import socket
import tempfile
import types
import unittest
from pathlib import Path

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import torch.nn.functional as functional
except ImportError:
    torch = None
    dist = None
    mp = None
    functional = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTORCH_MODEL_PATH = REPO_ROOT / "internal" / "pytorchruntime" / "model.py"
PYTORCH_WORKER_PATH = REPO_ROOT / "internal" / "training" / "workers" / "pytorch.py"
MLX_WORKER_PATH = REPO_ROOT / "internal" / "training" / "workers" / "mlx.py"

# Explicit numerical parity tolerances for chunked vs full-logit cross-entropy.
# FP32 preserves loss and gradients tightly across arbitrary chunk sizes.
FP32_LOSS_ATOL = 1e-5
FP32_GRAD_ATOL = 1e-5
# BF16 autocast can change individual low-precision rounding outcomes across
# GEMM batch-slice sizes, especially on small chunks, while staying tightly
# bounded on the scalar objective and gradient norm (aligned with
# testing/python/pytorch_precision_resume.py BF16 policy).
BF16_LOSS_ATOL = 5e-3
BF16_LOSS_RTOL = 2e-3
BF16_GRAD_ATOL = 2e-3
BF16_GRAD_RTOL = 5e-2


def _load_pytorch_worker():
    module = types.ModuleType("waldo_pytorch_worker_chunked_ce")
    module.__file__ = str(PYTORCH_WORKER_PATH)
    model_src = PYTORCH_MODEL_PATH.read_text(encoding="utf-8")
    worker_src = PYTORCH_WORKER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(worker_src, filename=str(PYTORCH_WORKER_PATH))
    if isinstance(tree.body[-1], ast.Try):
        tree.body = tree.body[:-1]
    exec(compile(model_src, str(PYTORCH_MODEL_PATH), "exec"), module.__dict__)
    exec(compile(tree, str(PYTORCH_WORKER_PATH), "exec"), module.__dict__)
    return module


def _architecture(*, tie=True, layers=2, hidden=16, intermediate=40, vocab=259):
    return {
        "family": "decoder-transformer",
        "context_tokens": 32,
        "vocabulary_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "layers": layers,
        "attention_heads": 4,
        "key_value_heads": 2,
        "tie_embeddings": tie,
        "parameter_dtype": "float32",
        "dropout": 0.0,
        "qk_normalization": False,
        "initialization": "normal",
        "tokenizer": {"name": "byte", "revision": "builtin-byte-schema-1"},
    }


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _begin_payload(
    arch,
    *,
    chunk_tokens=0,
    steps=3,
    batch_size=2,
    grad_accum=1,
    seq_len=12,
    precision="float32",
    seed=77,
    run_id="run-chunked-ce",
    resume=None,
):
    arch_sha = hashlib.sha256(json.dumps(arch, sort_keys=True).encode("utf-8")).hexdigest()
    payload = {
        "kind": "begin",
        "schema": 1,
        "model_id": "model-chunked-ce",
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
        "evaluation_set": {"records": 5, "text_bytes": 160},
        "parameters": {
            "steps": steps,
            "batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "sequence_length": seq_len,
            "learning_rate": 5e-3,
            "seed": seed,
            "compute_precision": precision,
            "activation_checkpointing": False,
            "compile": False,
            "cross_entropy_chunk_tokens": chunk_tokens,
            "checkpoint_every": 1,
            "evaluate_every": 0,
            "optimizer": {
                "name": "adamw",
                "weight_decay": 0.0,
                "beta1": 0.9,
                "beta2": 0.95,
                "epsilon": 1e-8,
            },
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


def _records(count=48):
    return [{"corpus": "unit", "text": f"rec {idx:02d} xyz"} for idx in range(count)]


def _ddp_qual_worker(rank, world_size, port, work_dir, result_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from torch.nn.parallel import DistributedDataParallel

        w = _load_pytorch_worker()
        arch = _architecture(tie=False, layers=2, hidden=16, intermediate=32, vocab=97)
        torch.manual_seed(1234)
        base_model = w.DecoderLM(arch)
        base_model.initialize()
        init_state = copy.deepcopy(base_model.state_dict())

        # Fixed per-rank batches across 2 accumulation micro-batches x 2 optimizer steps.
        gen = torch.Generator().manual_seed(900 + rank)
        step_batches = []
        for _step in range(2):
            micros = []
            for _micro in range(2):
                toks = torch.randint(3, arch["vocabulary_size"], (2, 17), generator=gen)
                msk = torch.ones((2, 16), dtype=torch.float32)
                msk[1, -3:] = 0.0
                micros.append((toks[:, :-1], toks[:, 1:], msk))
            step_batches.append(micros)

        def run_ddp(chunk_tokens, resume_at_step=None):
            m = w.DecoderLM(arch)
            m.load_state_dict(copy.deepcopy(init_state))
            ddp = DistributedDataParallel(m)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-2, weight_decay=0.0)
            losses = []
            ckpt_path = os.path.join(work_dir, f"ddp_rank{rank}_chunk{chunk_tokens}.pt")
            for step_idx, micros in enumerate(step_batches):
                if resume_at_step is not None and step_idx == resume_at_step:
                    if rank == 0:
                        torch.save({"model": ddp.module.state_dict(), "opt": opt.state_dict()}, ckpt_path)
                    dist.barrier()
                    # Reconstruct fresh DDP + optimizer from checkpoint on every rank.
                    snap = torch.load(
                        os.path.join(work_dir, f"ddp_rank0_chunk{chunk_tokens}.pt"),
                        map_location="cpu",
                        weights_only=True,
                    )
                    m2 = w.DecoderLM(arch)
                    m2.load_state_dict(snap["model"])
                    ddp = DistributedDataParallel(m2)
                    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-2, weight_decay=0.0)
                    opt.load_state_dict(snap["opt"])
                opt.zero_grad(set_to_none=True)
                total_loss_sum = 0.0
                total_tokens = 0.0
                for micro_idx, (inp, tgt, msk) in enumerate(micros):
                    sync_ctx = ddp.no_sync() if micro_idx < len(micros) - 1 else contextlib.nullcontext()
                    with sync_ctx:
                        if chunk_tokens > 0:
                            loss_sum = ddp(inp, targets=tgt, mask=msk, cross_entropy_chunk_tokens=chunk_tokens)
                        else:
                            logits = ddp(inp)
                            loss_sum = (
                                functional.cross_entropy(
                                    logits.float().reshape(-1, logits.shape[-1]),
                                    tgt.reshape(-1),
                                    reduction="none",
                                ).reshape_as(msk)
                                * msk
                            ).sum()
                        (loss_sum * world_size).backward()
                    total_loss_sum += float(loss_sum.detach().item())
                    total_tokens += float(msk.sum().item())
                stats = torch.tensor([total_loss_sum, total_tokens], dtype=torch.float64)
                dist.all_reduce(stats)
                for p in ddp.parameters():
                    if p.grad is not None:
                        p.grad.div_(float(stats[1].item()))
                opt.step()
                losses.append(float(stats[0].item() / stats[1].item()))
            return losses, {k: v.detach().cpu().clone() for k, v in ddp.module.state_dict().items()}

        full_losses, full_w = run_ddp(0)
        chunk_losses, chunk_w = run_ddp(7)
        resumed_losses, resumed_w = run_ddp(7, resume_at_step=1)

        if rank == 0:
            max_loss_diff = max(abs(a - b) for a, b in zip(full_losses, chunk_losses))
            max_weight_diff = max(float((full_w[k] - chunk_w[k]).abs().max().item()) for k in full_w)
            resume_exact = all(torch.equal(chunk_w[k], resumed_w[k]) for k in chunk_w)
            result_queue.put(
                {
                    "ok": True,
                    "max_loss_diff": max_loss_diff,
                    "max_weight_diff": max_weight_diff,
                    "resume_exact": resume_exact,
                    "chunk_losses": chunk_losses,
                    "resumed_losses": resumed_losses,
                }
            )
    except Exception as exc:
        if rank == 0:
            result_queue.put({"ok": False, "error": repr(exc)})
        raise
    finally:
        dist.destroy_process_group()


def _fsdp2_qual_worker(rank, world_size, port, tie, work_dir, result_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed._composable.fsdp import fully_shard
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
            get_optimizer_state_dict,
            set_model_state_dict,
            set_optimizer_state_dict,
        )
        from torch.distributed.device_mesh import init_device_mesh

        w = _load_pytorch_worker()
        arch = _architecture(tie=tie, layers=2, hidden=16, intermediate=32, vocab=97)
        torch.manual_seed(4321)
        base_model = w.DecoderLM(arch)
        base_model.initialize()
        init_state = copy.deepcopy(base_model.state_dict())

        gen = torch.Generator().manual_seed(1200 + rank)
        step_batches = []
        for _step in range(2):
            toks = torch.randint(3, arch["vocabulary_size"], (2, 17), generator=gen)
            msk = torch.ones((2, 16), dtype=torch.float32)
            msk[0, -2:] = 0.0
            step_batches.append((toks[:, :-1], toks[:, 1:], msk))

        mesh = init_device_mesh("cpu", (world_size,))

        def wrap_fsdp(state_dict):
            m = w.DecoderLM(arch)
            m.load_state_dict(copy.deepcopy(state_dict))
            for layer in m.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(m, mesh=mesh)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0, foreach=False)
            return m, opt

        def run_fsdp(chunk_tokens, resume_at_step=None):
            m, opt = wrap_fsdp(init_state)
            losses = []
            ckpt_path = os.path.join(work_dir, f"fsdp_tie{int(tie)}_chunk{chunk_tokens}.pt")
            for step_idx, (inp, tgt, msk) in enumerate(step_batches):
                if resume_at_step is not None and step_idx == resume_at_step:
                    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
                    msd = get_model_state_dict(m, options=opts)
                    osd = get_optimizer_state_dict(m, opt, options=opts)
                    if rank == 0:
                        torch.save({"model": msd, "opt": osd}, ckpt_path)
                    dist.barrier()
                    snap = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                    m, opt = wrap_fsdp(init_state)
                    set_model_state_dict(m, model_state_dict=snap["model"], options=opts)
                    set_optimizer_state_dict(m, opt, optim_state_dict=snap["opt"], options=opts)
                opt.zero_grad(set_to_none=True)
                if chunk_tokens > 0:
                    loss_sum = m(inp, targets=tgt, mask=msk, cross_entropy_chunk_tokens=chunk_tokens)
                else:
                    logits = m(inp)
                    loss_sum = (
                        functional.cross_entropy(
                            logits.float().reshape(-1, logits.shape[-1]),
                            tgt.reshape(-1),
                            reduction="none",
                        ).reshape_as(msk)
                        * msk
                    ).sum()
                local_tokens = float(msk.sum().item())
                stats = torch.tensor([float(loss_sum.detach().item()), local_tokens], dtype=torch.float64)
                dist.all_reduce(stats)
                (loss_sum * world_size / float(stats[1].item())).backward()
                opt.step()
                losses.append(float(stats[0].item() / stats[1].item()))
            final_full = get_model_state_dict(m, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            return losses, final_full

        full_losses, full_w = run_fsdp(0)
        chunk_losses, chunk_w = run_fsdp(7)
        resumed_losses, resumed_w = run_fsdp(7, resume_at_step=1)

        if rank == 0:
            max_loss_diff = max(abs(a - b) for a, b in zip(full_losses, chunk_losses))
            max_weight_diff = max(float((full_w[k] - chunk_w[k]).abs().max().item()) for k in full_w)
            resume_max_diff = max(float((chunk_w[k] - resumed_w[k]).abs().max().item()) for k in chunk_w)
            result_queue.put(
                {
                    "ok": True,
                    "max_loss_diff": max_loss_diff,
                    "max_weight_diff": max_weight_diff,
                    "resume_max_diff": resume_max_diff,
                    "chunk_losses": chunk_losses,
                    "resumed_losses": resumed_losses,
                }
            )
    except Exception as exc:
        if rank == 0:
            result_queue.put({"ok": False, "error": repr(exc)})
        raise
    finally:
        dist.destroy_process_group()


class ChunkedCrossEntropyTests(unittest.TestCase):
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
        self.assertIn("MLX backend does not implement cross_entropy_chunk_tokens", mlx_py)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_fp32_loss_and_gradient_parity_and_bounded_logit_slices(self):
        w = self.worker
        for tie in (True, False):
            arch = _architecture(tie=tie, layers=2, hidden=16, intermediate=32, vocab=259)
            torch.manual_seed(2027)
            m_full = w.DecoderLM(arch)
            m_full.initialize()
            m_chunk = w.DecoderLM(arch)
            m_chunk.load_state_dict(copy.deepcopy(m_full.state_dict()))

            tokens = torch.randint(3, arch["vocabulary_size"], (3, 19))
            inputs, targets = tokens[:, :-1], tokens[:, 1:]
            mask = torch.ones((3, 18), dtype=torch.float32)
            mask[2, 7:] = 0.0  # partial final sequence mask

            logits_full = m_full(inputs)
            loss_full = (
                functional.cross_entropy(
                    logits_full.float().reshape(-1, logits_full.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                ).reshape_as(mask)
                * mask
            ).sum()
            loss_full.backward()

            observed_chunk_rows = []
            orig_linear = functional.linear

            def spy_linear(inp, weight, bias=None):
                if weight.shape[0] == arch["vocabulary_size"]:
                    observed_chunk_rows.append(int(inp.reshape(-1, inp.shape[-1]).shape[0]))
                return orig_linear(inp, weight, bias)

            w.functional.linear = spy_linear
            try:
                loss_chunk = m_chunk(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=7)
                loss_chunk.backward()
            finally:
                w.functional.linear = orig_linear

            self.assertGreater(len(observed_chunk_rows), 0)
            self.assertLessEqual(max(observed_chunk_rows), 7)
            torch.testing.assert_close(
                loss_chunk,
                loss_full,
                atol=FP32_LOSS_ATOL,
                rtol=4 * torch.finfo(torch.float32).eps,
            )
            for (name, p_full), (_, p_chunk) in zip(m_full.named_parameters(), m_chunk.named_parameters()):
                max_gdiff = float((p_full.grad - p_chunk.grad).abs().max().item())
                self.assertLess(max_gdiff, FP32_GRAD_ATOL, f"FP32 grad mismatch on {name} (tie={tie}): {max_gdiff}")

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_bf16_mixed_precision_explicit_rounding_tolerances(self):
        w = self.worker
        arch = _architecture(tie=False, layers=2, hidden=16, intermediate=32, vocab=259)
        torch.manual_seed(99)
        base = w.DecoderLM(arch)
        base.initialize()
        init_sd = copy.deepcopy(base.state_dict())

        tokens = torch.randint(3, arch["vocabulary_size"], (4, 17))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]  # 64 positions
        mask = torch.ones((4, 16), dtype=torch.float32)
        mask[3, 10:] = 0.0

        def run_bf16(chunk_tokens):
            m = w.DecoderLM(arch)
            m.load_state_dict(copy.deepcopy(init_sd))
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
                if chunk_tokens > 0:
                    loss_sum = m(inputs, targets=targets, mask=mask, cross_entropy_chunk_tokens=chunk_tokens)
                else:
                    logits = m(inputs)
                    loss_sum = (
                        functional.cross_entropy(
                            logits.float().reshape(-1, logits.shape[-1]),
                            targets.reshape(-1),
                            reduction="none",
                        ).reshape_as(mask)
                        * mask
                    ).sum()
            loss = loss_sum / mask.sum()
            loss.backward()
            return float(loss.detach().item()), {n: p.grad.detach().clone() for n, p in m.named_parameters()}

        loss_full, g_full = run_bf16(0)
        loss_c7, g_c7 = run_bf16(7)
        loss_c64, g_c64 = run_bf16(64)

        self.assertTrue(torch.isfinite(torch.tensor(loss_c7)))
        self.assertLessEqual(abs(loss_full - loss_c7), BF16_LOSS_ATOL + BF16_LOSS_RTOL * abs(loss_full))
        for name, gf in g_full.items():
            gc7 = g_c7[name]
            self.assertTrue(torch.isfinite(gc7).all())
            torch.testing.assert_close(gc7, gf, atol=BF16_GRAD_ATOL, rtol=BF16_GRAD_RTOL)
            # When chunk_tokens covers the full microbatch (64), BF16 GEMM layout matches exactly.
            self.assertTrue(torch.equal(g_c64[name], gf), f"BF16 chunk=64 differed from full on {name}")
        self.assertEqual(loss_full, loss_c64)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_trainer_target_counts_eval_and_checkpoint_resume_parity(self):
        w = self.worker
        arch = _architecture(tie=True, layers=2, hidden=16, intermediate=32, vocab=259)
        recs = _records(48)
        eval_recs = [{"corpus": "eval", "text": f"eval sample {i:02d} partial tail"} for i in range(5)]

        def ckpt_paths(root_dir, ckpt_obj, prefix):
            out = []
            for art in ckpt_obj["artifacts"]:
                rel = art["path"]
                if rel.startswith(prefix + "/"):
                    rel = rel[len(prefix) + 1 :]
                out.append(os.path.join(root_dir, rel))
            return out

        with tempfile.TemporaryDirectory() as d_full, tempfile.TemporaryDirectory() as d_chunk, tempfile.TemporaryDirectory() as d_res:
            t_full = w.Trainer(_begin_payload(arch, chunk_tokens=0, steps=3), d_full, "runs/full", "cpu")
            t_chunk = w.Trainer(_begin_payload(arch, chunk_tokens=7, steps=3), d_chunk, "runs/chunk", "cpu")
            for er in eval_recs:
                t_full.add_evaluation_record(er)
                t_chunk.add_evaluation_record(er)
            for rec in recs:
                t_full.add_record(rec)
                t_chunk.add_record(rec)
                if t_full.step_number >= 3 and t_chunk.step_number >= 3:
                    break
            self.assertEqual(t_full.consumed_tokens, t_chunk.consumed_tokens)
            self.assertEqual(t_full.evaluation_token_targets, t_chunk.evaluation_token_targets)
            eval_full = t_full.evaluate_model(t_full.model, mixed_precision=False, compiled=False)
            eval_chunk = t_chunk.evaluate_model(t_chunk.model, mixed_precision=False, compiled=False)
            self.assertLess(abs(eval_full - eval_chunk), FP32_LOSS_ATOL)
            ref_chunk_weights = {k: v.detach().cpu().clone() for k, v in t_chunk.model.state_dict().items()}

            # Interrupted chunked Trainer: stop at step 1, resume cleanly to step 3 -> bit-identical weights.
            t1 = w.Trainer(_begin_payload(arch, chunk_tokens=7, steps=3), d_res, "runs/res", "cpu")
            for rec in recs:
                t1.add_record(rec)
                if t1.step_number >= 1:
                    break
            self.assertEqual(t1.step_number, 1)
            ckpt1 = t1.checkpoints[-1]
            resume1 = {
                "step": ckpt1["step"],
                "tokens": ckpt1["tokens"],
                "checkpoint": ckpt1,
                "checkpoints": list(t1.checkpoints),
                "paths": ckpt_paths(d_res, ckpt1, "runs/res"),
            }
            t2 = w.Trainer(_begin_payload(arch, chunk_tokens=7, steps=3, resume=resume1), d_res, "runs/res", "cpu")
            for rec in recs:
                t2.add_record(rec)
                if t2.step_number >= 3:
                    break
            self.assertEqual(t2.step_number, 3)
            self.assertEqual(t2.consumed_tokens, t_chunk.consumed_tokens)
            for k, ref_tensor in ref_chunk_weights.items():
                self.assertTrue(
                    torch.equal(t2.model.state_dict()[k].detach().cpu(), ref_tensor),
                    f"chunked Trainer resume mismatch on {k}",
                )

    @unittest.skipIf(torch is None or not dist.is_available(), "requires PyTorch distributed")
    def test_ddp_two_rank_chunked_ce_parity_and_resume(self):
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _find_free_port()
        with tempfile.TemporaryDirectory() as work_dir:
            mp.spawn(_ddp_qual_worker, args=(2, port, work_dir, q), nprocs=2, join=True)
        res = q.get(timeout=30)
        self.assertTrue(res["ok"], f"DDP worker failed: {res}")
        self.assertLess(res["max_loss_diff"], FP32_LOSS_ATOL)
        self.assertLess(res["max_weight_diff"], FP32_GRAD_ATOL)
        self.assertTrue(res["resume_exact"])

    @unittest.skipIf(torch is None or not dist.is_available(), "requires PyTorch distributed")
    def test_fsdp2_two_rank_chunked_ce_parity_and_resume(self):
        for tie in (True, False):
            ctx = mp.get_context("spawn")
            q = ctx.Queue()
            port = _find_free_port()
            with tempfile.TemporaryDirectory() as work_dir:
                mp.spawn(_fsdp2_qual_worker, args=(2, port, tie, work_dir, q), nprocs=2, join=True)
            res = q.get(timeout=30)
            self.assertTrue(res["ok"], f"FSDP2 worker (tie={tie}) failed: {res}")
            self.assertLess(res["max_loss_diff"], FP32_LOSS_ATOL)
            self.assertLess(res["max_weight_diff"], FP32_GRAD_ATOL)
            self.assertLess(res["resume_max_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
