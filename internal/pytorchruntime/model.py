# Copyright (c) 2026 OpenWALDO Project contributors
# Copyright (c) 2026 CtrlIQ, Inc.
# Copyright (c) 2026 Gregory M. Kurtzer
# SPDX-License-Identifier: Apache-2.0

import math

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, hidden, epsilon=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.epsilon = epsilon

    def forward(self, value):
        normalized = value.float() * torch.rsqrt(value.float().pow(2).mean(-1, keepdim=True) + self.epsilon)
        return normalized.to(value.dtype) * self.weight


def rotate_half(value):
    first = value[..., : value.shape[-1] // 2]
    second = value[..., value.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


class Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, qk_normalization=False):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = hidden // heads
        self.qk_normalization = qk_normalization
        kv_width = self.head_dim * kv_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, kv_width, bias=False)
        self.v_proj = nn.Linear(hidden, kv_width, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def rope(self, value):
        length = value.shape[2]
        positions = torch.arange(length, device=value.device, dtype=torch.float32)
        frequencies = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=value.device, dtype=torch.float32) / self.head_dim))
        angles = torch.outer(positions, frequencies)
        angles = torch.cat((angles, angles), dim=-1).to(value.dtype)[None, None, :, :]
        return value * angles.cos() + rotate_half(value) * angles.sin()

    def forward(self, value):
        batch, length, _ = value.shape
        query = self.q_proj(value).reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(value).reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        val = self.v_proj(value).reshape(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        query = self.rope(query)
        key = self.rope(key)
        if self.qk_normalization:
            query = query * torch.rsqrt(query.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(query.dtype)
            key = key * torch.rsqrt(key.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(key.dtype)
        if self.heads != self.kv_heads:
            repeats = self.heads // self.kv_heads
            key = key.repeat_interleave(repeats, dim=1)
            val = val.repeat_interleave(repeats, dim=1)
        attended = functional.scaled_dot_product_attention(query, key, val, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(attended)


class FeedForward(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, value):
        return self.down(functional.silu(self.gate(value)) * self.up(value))


class DecoderBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, kv_heads, dropout, qk_normalization):
        super().__init__()
        self.attention_norm = RMSNorm(hidden)
        self.attention = Attention(hidden, heads, kv_heads, qk_normalization)
        self.ffn_norm = RMSNorm(hidden)
        self.feed_forward = FeedForward(hidden, intermediate)
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, value):
        value = value + self.residual_dropout(self.attention(self.attention_norm(value)))
        return value + self.residual_dropout(self.feed_forward(self.ffn_norm(value)))


@torch.no_grad()
def stiefel_matrix(out_dim, in_dim, target_std):
    """Draw a Haar-uniform semi-orthogonal matrix scaled to exact target RMS."""
    rows, cols = int(out_dim), int(in_dim)
    if rows >= cols:
        sample = torch.randn((rows, cols), dtype=torch.float32)
        q, r = torch.linalg.qr(sample, mode="reduced")
        diag = torch.diagonal(r, 0)
        q = q * torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag)).unsqueeze(0)
    else:
        sample = torch.randn((cols, rows), dtype=torch.float32)
        q, r = torch.linalg.qr(sample, mode="reduced")
        diag = torch.diagonal(r, 0)
        q = (q * torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag)).unsqueeze(0)).T
    rms = float(q.pow(2).mean().sqrt().item())
    return q * (target_std / max(rms, 1e-12))


@torch.no_grad()
def orthogonalize_swiglu_up_vs_gate(w_up, w_gate, eps=1e-12):
    """Row-wise Gram-Schmidt projection making SwiGLU up rows orthogonal to gate rows."""
    g = w_gate.float()
    u = w_up.float()
    dot = (u * g).sum(dim=-1, keepdim=True)
    gnorm2 = (g * g).sum(dim=-1, keepdim=True).clamp_min(eps)
    u_orth = u - (dot / gnorm2) * g
    orig_norm = u.norm(dim=-1, keepdim=True)
    new_norm = u_orth.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (u_orth * (orig_norm / new_norm)).to(dtype=w_up.dtype)


@torch.no_grad()
def lowdin_decorrelate_experts(experts_3d, ridge=1e-5):
    """Symmetric Lowdin G^{-1/2} X decorrelation across [E, out, in] expert tensors."""
    count = experts_3d.shape[0]
    if count <= 1:
        return experts_3d
    orig_rms = float(experts_3d.float().pow(2).mean().sqrt().item())
    flat = experts_3d.float().reshape(count, -1)
    normed = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    gram = normed @ normed.T
    evals, evecs = torch.linalg.eigh(gram)
    inv_sqrt = evals.clamp_min(ridge).rsqrt()
    g_inv_sqrt = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.T
    out = (g_inv_sqrt @ normed).reshape_as(experts_3d)
    new_rms = float(out.pow(2).mean().sqrt().item())
    return (out * (orig_rms / max(new_rms, 1e-12))).to(dtype=experts_3d.dtype)


class DecoderLM(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        vocabulary = architecture["vocabulary_size"]
        hidden = architecture["hidden_size"]
        self.tie_embeddings = architecture["tie_embeddings"]
        self.activation_checkpointing = False
        self.embedding = nn.Embedding(vocabulary, hidden)
        self.layers = nn.ModuleList([
            DecoderBlock(
                hidden,
                architecture["intermediate_size"],
                architecture["attention_heads"],
                architecture["key_value_heads"],
                architecture.get("dropout", 0.0),
                architecture.get("qk_normalization", False),
            )
            for _ in range(architecture["layers"])
        ])
        self.norm = RMSNorm(hidden)
        if not self.tie_embeddings:
            self.output = nn.Linear(hidden, vocabulary, bias=False)

    def initialize(self):
        init_mode = self.architecture.get("initialization", "normal")
        residual_std = 0.02 / math.sqrt(2 * max(len(self.layers), 1))
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
        if init_mode == "depth-scaled":
            for layer in self.layers:
                nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=residual_std)
                nn.init.normal_(layer.feed_forward.down.weight, mean=0.0, std=residual_std)
        elif init_mode in ("stiefel-depth-scaled", "axial-crystal"):
            with torch.no_grad():
                for layer in self.layers:
                    for proj, std in (
                        (layer.attention.q_proj, 0.02),
                        (layer.attention.k_proj, 0.02),
                        (layer.attention.v_proj, 0.02),
                        (layer.attention.o_proj, residual_std),
                        (layer.feed_forward.gate, 0.02),
                        (layer.feed_forward.up, 0.02),
                        (layer.feed_forward.down, residual_std),
                    ):
                        proj.weight.copy_(stiefel_matrix(proj.weight.shape[0], proj.weight.shape[1], std).to(dtype=proj.weight.dtype, device=proj.weight.device))
                    if init_mode == "axial-crystal":
                        layer.feed_forward.up.weight.copy_(
                            orthogonalize_swiglu_up_vs_gate(layer.feed_forward.up.weight, layer.feed_forward.gate.weight)
                        )
                if init_mode == "axial-crystal":
                    for name, param in self.named_parameters():
                        if param.ndim == 3 and ("experts_" in name):
                            param.copy_(lowdin_decorrelate_experts(param))

    def forward(self, tokens):
        value = self.embedding(tokens)
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                value = checkpoint(layer, value, use_reentrant=False)
            else:
                value = layer(value)
        value = self.norm(value)
        if self.tie_embeddings:
            return functional.linear(value, self.embedding.weight)
        return self.output(value)


# Worker scripts may retain older local definitions while schema-1 artifacts
# migrate. These aliases make the shared implementation authoritative.
WALDO_SHARED_RMS_NORM = RMSNorm
WALDO_SHARED_ATTENTION = Attention
WALDO_SHARED_FEED_FORWARD = FeedForward
WALDO_SHARED_DECODER_BLOCK = DecoderBlock
WALDO_SHARED_DECODER_LM = DecoderLM
