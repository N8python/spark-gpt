"""sparkgpt: DDP muP byte-level LM pretrainer for DGX Spark (GB10).

One training file, one recipe (tokenize_data.py holds the tokenizer and writes
the memory-mapped document caches this file reads). Qwen3-shaped decoder over
raw UTF-8 bytes (vocab 259: 256 bytes + BOS/EOS/PAD), with optional
stock-exportable Qwen3-MoE feed-forward layers, trained with:

  * Whole-document varlen packing -- every batch has the same static
    --tokens-per-batch shape, but document boundaries are NEVER cut. Unused
    tail positions are PAD filler with ignored loss targets. Attention is
    flash-varlen and block-diagonal at document/filler boundaries: no
    inter-document attention, and RoPE restarts per segment.
  * muP width scaling (always on). Base hparams are defined at width
    --mup-base-dim (256) and transfer: hidden init 0.02*sqrt(base/width),
    residual writers (o/down) get an extra 1/sqrt(2L), embedding std constant,
    lm_head UNTIED + zero-init (init loss = ln 259), AdamW lm_head lr scaled
    by base/width. Muon lr needs NO width scaling (the orthogonalized update
    with the aspect-ratio factor is width-invariant). Verified 2026-07-01:
    optimal muon-lr 4e-3 at widths 256/512/1024. Keep head_dim fixed (128)
    across the width family.
  * Muon/AdamW hybrid (always). 2-D body and packed 3-D expert matrices ->
    Muon (NO weight decay); embedding, lm_head, norm gains, and routers ->
    AdamW (routers have no weight decay).
  * Optional Qwen3-MoE (--num-experts > 0): fp32 softmax top-k routing,
    selected-probability renormalization, packed BF16 grouped GEMM, and a
    filler-masked load-balancing loss aggregated globally across DDP ranks.
  * DDP across Spark nodes via torchrun; packed batches are sharded round-robin by
    rank. Single-process runs need no torchrun.

Defaults are a Chinchilla-optimal 50M run: 50M model (16L / 512d / 4Q+2KV
heads / head_dim 128 / MLP 1536) on 1B fineweb tokens (~72k tok/s single
node = ~4h; ~140k tok/s on both Sparks = ~2h).
The same hparams transfer to any width in the family (fix head_dim=128,
kv = heads/2, MLP = 3*dim); the Qwen3-0.6B shape (440.7M params) is:

  --model-layers 28 --model-dim 1024 --attention-heads 16 --kv-heads 8 \
  --intermediate-size 3072

Canonical runs:

  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # always, on Spark
  # single node (0.6B shape runs ~15.4k tok/s on one GB10):
  python train.py --run-name <name> --train-path lang_data/fineweb_2b.jsonl \
      --target-tokens 2000000000 --save-final \
      --val-path lang_data/fineweb_10m_val_fixed_seed0.jsonl
  # two nodes (run on each node with its own --node-rank; rank 0 is master):
  torchrun --nnodes 2 --node-rank <0|1> --nproc-per-node 1 \
      --master-addr <node0-ip> --master-port 29500 train.py ...

Hard-won GB10 (sm_121) facts -- do not relearn these:
  * compile mode "default" only: reduce-overhead's cudagraph pools OOM unified
    memory. mode "max-autotune" never tried Triton GEMMs here at all: inductor's
    is_big_gpu() gate (>= 68 SMs) silently disables its GEMM templates on the
    48-SM GB10. With the gate bypassed (--autotune-gemm, default on) Triton
    beats cuBLAS on the output-heavy shapes (+4.3% dense); cuBLAS addmm with a
    matrix bias is 1.8-2.5x slower than mm on sm_121, so residual-add-after-
    GEMM is exactly where the Triton template wins most.
  * torch._grouped_mm on sm_121 is the host-synchronizing per-expert cuBLAS
    fallback; the Triton grouped GEMMs in this file (device offsets, fused
    SwiGLU epilogue, natural-layout weight gradient) are 13-31% faster per
    expert GEMM and free the CPU. Inductor's own grouped template (TMA loads)
    loses to aten on the 2d x 3d expert shapes; its prologue-fusion heuristics
    refuse the SwiGLU backward (reads > writes, fp32 math), so only the
    forward fusion is reachable through the compiler.
  * With --fp8-mlp, activation scales are delayed and conversions fused.
    Avoid separate dynamic casts of full activation tensors on GB10.
  * Embedding is not autocast by PyTorch. Cast its output to the active
    autocast dtype once or every residual add promotes back to fp32; keeping
    the 0.6B residual stream in bf16 improved throughput by ~9% on GB10.
  * torch.compile traps: max_seqlen must be a CONSTANT python int and
    cu_seqlens' varying length must be mark_dynamic'd, else a silent
    recompile-limit eager fallback costs 2x throughput and +30 GB.
  * muon-lr 1e-2 (the old 20M-model default) diverges at 440M without muP.
  * cuBLAS batched bf16 bmm/baddbmm is mis-tuned on sm_121 for the Muon
    Newton-Schulz stacks (32x32 wmma kernels, ~19-34 TFLOP/s, and baddbmm
    copies its bias matrix into the output first); the hand-written Triton
    batched GEMM in _newtonschulz5_batched runs them at 51-64 TFLOP/s with
    bit-identical results. Keep its tile configs shape-derived (never
    autotuned) so DDP ranks stay bit-identical.
  * flash-attn >= 2.7 varlen is a torch custom op: keep it INSIDE the
    compiled graph (one graph per fwd/bwd), with cu_seqlens mark_dynamic'd.
  * Inductor launches user Triton kernels with runtime Python floats typed
    fp64 (Triton's own launcher uses fp32): a float argument silently turns
    the math it touches into fp64 (~1/64 rate on GB10). Make such arguments
    tl.constexpr. Inductor also clones the whole base tensor (a 100 MB copy per
    layer here) when a user Triton kernel writes into a view, or receives one
    buffer as two mutable arguments: pass whole tensors plus offsets, one
    mutable output per kernel. At dim 512 everything but attention is bandwidth-bound, so
    the win is in fewer passes, not faster ones: the q/k norm + RoPE path was
    9 inductor kernels moving ~2x its minimum bytes (_QKNormRoPEAttention).

Checkpoints: --save-final writes model_final.pt (native fused layout) plus a
READY-TO-LOAD HF directory checkpoints/<run>/hf/ (stock Qwen3ForCausalLM or
Qwen3MoeForCausalLM config + fp32 safetensors + byte tokenizer as a plain
tokenizer.json -- no custom code, no trust_remote_code). Periodic
--save-every checkpoints get an hf_step<N>/ twin on rank 0. RoPE is standard
rotate-half throughout.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from flash_attn import flash_attn_varlen_func

try:  # ships with every CUDA torch wheel; only used by the Muon optimizer
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only test environments
    triton = None

from tokenize_data import (  # tokenizers + tokenized document caches
    BOS, BYTE_TOKENIZER, EOS, PAD, SPECIAL_TOKENS, TOKENIZER_FILE, VOCAB_SIZE, DocumentTokens,
    is_document_cache, load_document_cache, manifest_digest,
)
LOSS_IGNORE_INDEX = -100
PACKING_FORMAT = "whole_document_static_v1"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 512
    num_hidden_layers: int = 16
    intermediate_size: int = 1536
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 4096
    rope_theta: float = 1_000_000.0
    num_experts: int = 0
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 768
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 1e-3


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return out.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def _varlen_attention(q, k, v, cu_seqlens, max_seqlen):
    """Block-diagonal causal attention over packed segments.

    flash-attn >= 2.7 registers its varlen kernels as torch custom ops, so
    this traces into the compiled graph (one graph per forward/backward
    instead of a graph break per layer). cu_seqlens has a data-dependent
    LENGTH (docs per window); the trainer marks that dim dynamic so no
    per-window recompile occurs."""
    return flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
        causal=True,
    )


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.qkv_proj = nn.Linear(
            dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    @staticmethod
    def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (T, heads, head_dim); cos/sin: (T, head_dim). HF/mlx qwen3
        # rotate-half. Cast HERE: under autocast x is bf16 while cos/sin ride
        # in fp32, and flash_attn rejects fp32.
        half = x.shape[-1] // 2
        rotate_half = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos.to(x.dtype)[:, None, :] + rotate_half * sin.to(x.dtype)[:, None, :]

    def forward(self, x, rope, cu_seqlens, max_seqlen, attn_tiles=None):
        # rope = (cos, sin, cos_table, sin_table, position_ids): the per-token
        # rows for the unfused path, the fp32 tables + positions for the fused one.
        cos, sin, cos_table, sin_table, position_ids = rope
        total = x.shape[0]
        qkv = self.qkv_proj(x)
        if _use_fused_qk_rope(qkv, self.head_dim):
            out = _QKNormRoPEAttention.apply(
                qkv, self.q_norm.weight, self.k_norm.weight, cos_table, sin_table,
                position_ids, cu_seqlens, max_seqlen, self.n_heads, self.n_kv_heads,
                self.q_norm.eps, attn_tiles,
            )
            return self.o_proj(out.reshape(total, self.n_heads * self.head_dim))
        q, k, v = qkv.split(
            [self.n_heads * self.head_dim,
             self.n_kv_heads * self.head_dim,
             self.n_kv_heads * self.head_dim],
            dim=-1,
        )
        q = self._rope(self.q_norm(q.view(total, self.n_heads, self.head_dim)), cos, sin)
        k = self._rope(self.k_norm(k.view(total, self.n_kv_heads, self.head_dim)), cos, sin)
        v = v.view(total, self.n_kv_heads, self.head_dim)
        out = _varlen_attention(q, k, v, cu_seqlens, max_seqlen)
        return self.o_proj(out.reshape(total, self.n_heads * self.head_dim))

    def forward_with_norm(self, x, norm, rope, cu_seqlens, max_seqlen, attn_tiles=None):
        """x + self(norm(x)) as one _NormQKVAttention (norm folded into qkv_proj)."""
        _, _, cos_table, sin_table, position_ids = rope
        return _NormQKVAttention.apply(
            x, norm.weight, self.qkv_proj.weight, self.q_norm.weight, self.k_norm.weight,
            self.o_proj.weight, cos_table, sin_table, position_ids, cu_seqlens, max_seqlen,
            self.n_heads, self.n_kv_heads, norm.eps, self.q_norm.eps, attn_tiles,
            torch.is_grad_enabled(),
        )


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.gate_up_proj = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        # fp8 MLP state (see _FP8MLPBlock); per-rank, not checkpointed
        self.register_buffer("fp8_scale", torch.ones(5), persistent=False)
        self.register_buffer("fp8_amax", torch.zeros(5), persistent=False)
        self.register_buffer("fp8_seeded", torch.zeros(5, dtype=torch.bool), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _use_fused_swiglu(x):
            weight = self.gate_up_proj.weight.to(dtype=x.dtype).unsqueeze(0)
            offs = torch.full((1,), x.shape[0], device=x.device, dtype=torch.int32)
            return self.down_proj(_FusedSwiGLU.apply(x, weight, offs))
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


# --------------------------------------------------------------------------- #
# Fused qk-norm + RoPE around flash-attn varlen (Triton)
# --------------------------------------------------------------------------- #
FUSED_QK_ROPE = True  # --no-fused-qk-rope falls back to separate norm/RoPE ops


def _use_fused_qk_rope(qkv: torch.Tensor, head_dim: int) -> bool:
    # the kernels tile each head as two power-of-two halves
    return (FUSED_QK_ROPE and triton is not None and qkv.is_cuda
            and qkv.dtype == torch.bfloat16 and head_dim >= 32
            and head_dim & (head_dim - 1) == 0)


@triton.jit
def _qk_norm_rope_fwd_kernel(
    QKV, QW, KW, COS, SIN, POS, QOUT, KOUT, RSTD,
    T, stride_qkv,
    EPS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """q/k heads of one token block: per-head RMSNorm (fp32) then rotate-half
    RoPE, one bf16 rounding at the store (correctly rounded vs an fp64
    reference). Each head is handled as its two contiguous halves so
    rotate-half needs no permuted (unvectorizable) loads. EPS is a constexpr:
    inductor passes runtime Python floats as fp64, which would promote the
    rstd math to fp64."""
    HALF: tl.constexpr = D // 2
    rt = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    rh = tl.arange(0, HALF)
    t_mask = rt < T
    m = t_mask[:, None]
    pos = tl.load(POS + rt, mask=t_mask, other=0)
    table = pos[:, None] * D + rh[None, :]
    cos1 = tl.load(COS + table, mask=m, other=0.0)
    cos2 = tl.load(COS + table + HALF, mask=m, other=0.0)
    sin1 = tl.load(SIN + table, mask=m, other=0.0)
    sin2 = tl.load(SIN + table + HALF, mask=m, other=0.0)
    for h in tl.static_range(HQ + HKV):
        if h < HQ:
            w1 = tl.load(QW + rh)
            w2 = tl.load(QW + HALF + rh)
            out_ptrs = QOUT + rt[:, None] * (HQ * D) + h * D + rh[None, :]
        else:
            w1 = tl.load(KW + rh)
            w2 = tl.load(KW + HALF + rh)
            out_ptrs = KOUT + rt[:, None] * (HKV * D) + (h - HQ) * D + rh[None, :]
        row = QKV + rt[:, None] * stride_qkv + h * D + rh[None, :]
        x1 = tl.load(row, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(row + HALF, mask=m, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) / D + EPS)
        n1 = x1 * rstd[:, None] * w1[None, :]
        n2 = x2 * rstd[:, None] * w2[None, :]
        tl.store(out_ptrs, (n1 * cos1 - n2 * sin1).to(tl.bfloat16), mask=m)
        tl.store(out_ptrs + HALF, (n2 * cos2 + n1 * sin2).to(tl.bfloat16), mask=m)
        tl.store(RSTD + rt * (HQ + HKV) + h, rstd, mask=t_mask)


@triton.jit
def _qk_norm_rope_bwd_kernel(
    DQ, DK, QKV, QW, KW, COS, SIN, POS, RSTD, DQKV, DW,
    T, stride_qkv, stride_dqkv,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    """RoPE backward, then RMSNorm backward, for the q/k heads of one token
    block, written straight into the dq/dk columns of dqkv. Per-program partial
    norm-weight gradients go to DW[pid, 0 (q) | 1 (k), :] and are summed on the
    host side (deterministic, no atomics). The RoPE gradient is rounded to bf16
    before the norm backward, as the unfused graph materializes it in bf16."""
    HALF: tl.constexpr = D // 2
    pid = tl.program_id(0)
    rt = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rh = tl.arange(0, HALF)
    t_mask = rt < T
    m = t_mask[:, None]
    pos = tl.load(POS + rt, mask=t_mask, other=0)
    table = pos[:, None] * D + rh[None, :]
    cos1 = tl.load(COS + table, mask=m, other=0.0)
    cos2 = tl.load(COS + table + HALF, mask=m, other=0.0)
    sin1 = tl.load(SIN + table, mask=m, other=0.0)
    sin2 = tl.load(SIN + table + HALF, mask=m, other=0.0)
    dwq1 = tl.zeros((HALF,), dtype=tl.float32)
    dwq2 = tl.zeros((HALF,), dtype=tl.float32)
    dwk1 = tl.zeros((HALF,), dtype=tl.float32)
    dwk2 = tl.zeros((HALF,), dtype=tl.float32)
    for h in tl.static_range(HQ + HKV):
        if h < HQ:
            w1 = tl.load(QW + rh)
            w2 = tl.load(QW + HALF + rh)
            g_row = DQ + rt[:, None] * (HQ * D) + h * D + rh[None, :]
        else:
            w1 = tl.load(KW + rh)
            w2 = tl.load(KW + HALF + rh)
            g_row = DK + rt[:, None] * (HKV * D) + (h - HQ) * D + rh[None, :]
        g1 = tl.load(g_row, mask=m, other=0.0).to(tl.float32)
        g2 = tl.load(g_row + HALF, mask=m, other=0.0).to(tl.float32)
        dn1 = (g1 * cos1 + g2 * sin2).to(tl.bfloat16).to(tl.float32)
        dn2 = (g2 * cos2 - g1 * sin1).to(tl.bfloat16).to(tl.float32)
        row = QKV + rt[:, None] * stride_qkv + h * D + rh[None, :]
        x1 = tl.load(row, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(row + HALF, mask=m, other=0.0).to(tl.float32)
        r = tl.load(RSTD + rt * (HQ + HKV) + h, mask=t_mask, other=0.0)
        dw1 = dn1 * w1[None, :]
        dw2 = dn2 * w2[None, :]
        s = tl.sum(dw1 * x1, 1) + tl.sum(dw2 * x2, 1)
        if h < HQ:
            dwq1 += tl.sum(dn1 * (x1 * r[:, None]), 0)
            dwq2 += tl.sum(dn2 * (x2 * r[:, None]), 0)
        else:
            dwk1 += tl.sum(dn1 * (x1 * r[:, None]), 0)
            dwk2 += tl.sum(dn2 * (x2 * r[:, None]), 0)
        coef = (s * -0.5 * (r * r * r) * (2.0 / D))[:, None]
        out_ptrs = DQKV + rt[:, None] * stride_dqkv + h * D + rh[None, :]
        tl.store(out_ptrs, (coef * x1 + dw1 * r[:, None]).to(tl.bfloat16), mask=m)
        tl.store(out_ptrs + HALF, (coef * x2 + dw2 * r[:, None]).to(tl.bfloat16), mask=m)
    base = DW + pid * (2 * D) + rh
    tl.store(base, dwq1)
    tl.store(base + HALF, dwq2)
    tl.store(base + D, dwk1)
    tl.store(base + D + HALF, dwk2)


# --------------------------------------------------------------------------- #
# Triton varlen causal GQA attention (replaces flash-attn on the fused path)
# --------------------------------------------------------------------------- #
TRITON_ATTENTION = True  # --no-triton-attention falls back to flash-attn varlen


@triton.jit
def _attn_fwd_kernel(Q, K, V, O, LSE, CU, stride_v, v_col, SM_SCALE: tl.constexpr,
                     HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """One (query block, segment, query head) of block-diagonal causal attention:
    online softmax over the segment's keys up to the block's last row. GQA reads
    kv head h // (HQ // HKV). Writes O and the row log-sum-exp in base 2."""
    mb = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.program_id(2)
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    q_lo = start + mb * BLOCK_M
    if q_lo >= end:
        return
    hk = h // (HQ // HKV)
    rm = q_lo + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    rn0 = tl.arange(0, BLOCK_N)
    qmask = rm < end
    q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    for n0 in range(start, tl.minimum(q_lo + BLOCK_M, end), BLOCK_N):
        rn = n0 + rn0
        kmask = rn < end
        k = tl.load(K + rn[None, :] * (HKV * D) + hk * D + rd[:, None], mask=kmask[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale
        s = tl.where((rm[:, None] >= rn[None, :]) & kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None],
                    other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(O + rm[:, None] * (HQ * D) + h * D + rd[None, :], (acc / l_i[:, None]).to(tl.bfloat16),
             mask=qmask[:, None])
    tl.store(LSE + rm * HQ + h, m_i + tl.log2(l_i), mask=qmask)


@triton.jit
def _qk_norm_rope_bwd_tile(g1, g2, X, x_stride, x_col, RSTD, r_stride, r_col, W, COS, SIN,
                           POS, rows, rmask, DQKV, dqkv_stride, dqkv_col, RS,
                           HALF: tl.constexpr, D: tl.constexpr, SCALE_ROWS: tl.constexpr):
    """Epilogue shared by the fused attention backward kernels: g1/g2 are the two
    rotate-half halves of d(rotated q or k) for `rows` (already rounded to bf16);
    applies the RoPE backward (rounded to bf16, as the unfused graph materializes
    it), then the per-head RMSNorm backward against the pre-norm x read from qkv,
    writes d(pre-norm) into dqkv and returns the two halves of this tile's
    norm-weight gradient partial. SCALE_ROWS multiplies the stored gradient by
    RS[row] (the input RMSNorm's rstd, see _NormQKVAttention)."""
    m = rmask[:, None]
    rh = tl.arange(0, HALF)
    pos = tl.load(POS + rows, mask=rmask, other=0)
    table = pos[:, None] * D + rh[None, :]
    cos1 = tl.load(COS + table, mask=m, other=0.0)
    cos2 = tl.load(COS + table + HALF, mask=m, other=0.0)
    sin1 = tl.load(SIN + table, mask=m, other=0.0)
    sin2 = tl.load(SIN + table + HALF, mask=m, other=0.0)
    dn1 = (g1 * cos1 + g2 * sin2).to(tl.bfloat16).to(tl.float32)
    dn2 = (g2 * cos2 - g1 * sin1).to(tl.bfloat16).to(tl.float32)
    xr = X + x_col + rows[:, None] * x_stride + rh[None, :]
    x1 = tl.load(xr, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(xr + HALF, mask=m, other=0.0).to(tl.float32)
    r = tl.load(RSTD + r_col + rows * r_stride, mask=rmask, other=0.0)
    w1 = tl.load(W + rh)
    w2 = tl.load(W + HALF + rh)
    dw1 = dn1 * w1[None, :]
    dw2 = dn2 * w2[None, :]
    s = tl.sum(dw1 * x1, 1) + tl.sum(dw2 * x2, 1)
    coef = (s * -0.5 * (r * r * r) * (2.0 / D))[:, None]
    rr = r[:, None]
    if SCALE_ROWS:
        rs = tl.load(RS + rows, mask=rmask, other=0.0)[:, None]
        coef = coef * rs
        rr = rr * rs
    out = DQKV + dqkv_col + rows[:, None] * dqkv_stride + rh[None, :]
    tl.store(out, (coef * x1 + dw1 * rr).to(tl.bfloat16), mask=m)
    tl.store(out + HALF, (coef * x2 + dw2 * rr).to(tl.bfloat16), mask=m)
    return tl.sum(dn1 * (x1 * r[:, None]), 0), tl.sum(dn2 * (x2 * r[:, None]), 0)


@triton.jit
def _attn_bwd_dkdv_kernel(Q, K, V, DO, LSE, DELTA, DK, CU, stride_v, v_col, stride_dk, dk_col,
                          dv_col, X, RSTD, KW, COS, SIN, POS, DWK, RS, n_seq,
                          SM_SCALE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                          D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                          FUSE_QK: tl.constexpr, SCALE_ROWS: tl.constexpr):
    """dK, dV for one (key block, segment, kv head), looping over the kv head's
    HQ // HKV query heads (native GQA: no per-query-head buffers to sum) and the
    query blocks at or after the key block. Recomputes P from the saved LSE. DK is
    one 2-D buffer holding both dk (columns dk_col..) and dv (columns dv_col..):
    a single mutable argument, since inductor clones a buffer passed to a user
    kernel twice. With FUSE_QK the epilogue splits dK into its rotate-half halves,
    applies the RoPE + k-norm backward and writes d(pre-norm k) at dk_col of dqkv,
    plus this program's k-norm weight-gradient partial into DWK."""
    HALF: tl.constexpr = D // 2
    nb = tl.program_id(0)
    seq = tl.program_id(1)
    hk = tl.program_id(2)
    rh = tl.arange(0, HALF)
    if FUSE_QK:
        pidx = (nb * n_seq + seq) * HKV + hk
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    k_lo = start + nb * BLOCK_N
    if k_lo >= end:
        if FUSE_QK:  # every program owns a partial row; empty ones contribute zeros
            tl.store(DWK + pidx * D + rh, tl.zeros((HALF,), tl.float32))
            tl.store(DWK + pidx * D + HALF + rh, tl.zeros((HALF,), tl.float32))
        return
    rn = k_lo + tl.arange(0, BLOCK_N)
    rd = tl.arange(0, D)
    rm0 = tl.arange(0, BLOCK_M)
    kmask = rn < end
    k = tl.load(K + rn[:, None] * (HKV * D) + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    G: tl.constexpr = HQ // HKV
    m_start = start + ((k_lo - start) // BLOCK_M) * BLOCK_M
    for g in tl.static_range(G):
        h = hk * G + g
        for m0 in range(m_start, end, BLOCK_M):
            rm = m0 + rm0
            qmask = rm < end
            q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + rm * HQ + h, mask=qmask, other=0.0)
            dl = tl.load(DELTA + rm * HQ + h, mask=qmask, other=0.0)
            pt = tl.exp2(tl.dot(k, tl.trans(q)) * qk_scale - lse[None, :])
            pt = tl.where((rm[None, :] >= rn[:, None]) & qmask[None, :], pt, 0.0)
            dv = tl.dot(pt.to(tl.bfloat16), do, dv)
            dst = pt * (tl.dot(v, tl.trans(do)) - dl[None, :])
            dk = tl.dot(dst.to(tl.bfloat16), q, dk)
    dkb = (dk * SM_SCALE).to(tl.bfloat16)
    if FUSE_QK:  # split once, in the epilogue, into the rotate-half halves
        g1, g2 = tl.split(tl.permute(tl.reshape(dkb.to(tl.float32), (BLOCK_N, 2, HALF)), (0, 2, 1)))
        p1, p2 = _qk_norm_rope_bwd_tile(
            g1, g2, X, (HQ + 2 * HKV) * D, (HQ + hk) * D,
            RSTD, HQ + HKV, HQ + hk, KW, COS, SIN, POS, rn, kmask,
            DK, stride_dk, dk_col + hk * D, RS, HALF=HALF, D=D, SCALE_ROWS=SCALE_ROWS)
        tl.store(DWK + pidx * D + rh, p1)
        tl.store(DWK + pidx * D + HALF + rh, p2)
    else:
        tl.store(DK + dk_col + rn[:, None] * stride_dk + hk * D + rd[None, :], dkb, mask=kmask[:, None])
    if SCALE_ROWS:
        dv = dv * tl.load(RS + rn, mask=kmask, other=0.0)[:, None]
    tl.store(DK + dv_col + rn[:, None] * stride_dk + hk * D + rd[None, :], dv.to(tl.bfloat16),
             mask=kmask[:, None])


@triton.jit
def _attn_bwd_dq_kernel(Q, K, V, O, DO, LSE, DELTA, DQ, CU, stride_v, v_col,
                        X, RSTD, QW, COS, SIN, POS, DWQ, RS, n_seq, SM_SCALE: tl.constexpr,
                        HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FUSE_QK: tl.constexpr,
                        SCALE_ROWS: tl.constexpr):
    """dQ for one (query block, segment, query head), accumulated as its two
    rotate-half halves: no fp32 accumulator buffer, no atomics, no conversion pass.
    Runs before the dK/dV kernel and computes delta = rowsum(dO * O) itself (it
    loads the dO tile anyway), storing it to DELTA for that kernel. With FUSE_QK the epilogue applies the RoPE + q-norm backward and writes
    d(pre-norm q) into dqkv (DQ = dqkv base) plus a q-norm weight-gradient partial."""
    HALF: tl.constexpr = D // 2
    mb = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.program_id(2)
    rh = tl.arange(0, HALF)
    if FUSE_QK:
        pidx = (mb * n_seq + seq) * HQ + h
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    q_lo = start + mb * BLOCK_M
    if q_lo >= end:
        if FUSE_QK:
            tl.store(DWQ + pidx * D + rh, tl.zeros((HALF,), tl.float32))
            tl.store(DWQ + pidx * D + HALF + rh, tl.zeros((HALF,), tl.float32))
        return
    hk = h // (HQ // HKV)
    rm = q_lo + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    rn0 = tl.arange(0, BLOCK_N)
    qmask = rm < end
    q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    do = tl.load(DO + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    lse = tl.load(LSE + rm * HQ + h, mask=qmask, other=0.0)
    o = tl.load(O + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    dl = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + rm * HQ + h, dl, mask=qmask)
    dq = tl.zeros((BLOCK_M, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    for n0 in range(start, tl.minimum(q_lo + BLOCK_M, end), BLOCK_N):
        rn = n0 + rn0
        kmask = rn < end
        k = tl.load(K + rn[:, None] * (HKV * D) + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None],
                    other=0.0)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * qk_scale - lse[:, None])
        p = tl.where((rm[:, None] >= rn[None, :]) & kmask[None, :], p, 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - dl[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    dqb = (dq * SM_SCALE).to(tl.bfloat16)
    if FUSE_QK:  # split once, in the epilogue, into the rotate-half halves
        g1, g2 = tl.split(tl.permute(tl.reshape(dqb.to(tl.float32), (BLOCK_M, 2, HALF)), (0, 2, 1)))
        p1, p2 = _qk_norm_rope_bwd_tile(
            g1, g2, X, (HQ + 2 * HKV) * D, h * D,
            RSTD, HQ + HKV, h, QW, COS, SIN, POS, rm, qmask,
            DQ, (HQ + 2 * HKV) * D, h * D, RS, HALF=HALF, D=D, SCALE_ROWS=SCALE_ROWS)
        tl.store(DWQ + pidx * D + rh, p1)
        tl.store(DWQ + pidx * D + HALF + rh, p2)
    else:
        tl.store(DQ + rm[:, None] * (HQ * D) + h * D + rd[None, :], dqb, mask=qmask[:, None])


@triton.jit
def _attn_fwd_packed_kernel(Q, K, V, O, LSE, CU, TSEQ, TBLK, stride_v, v_col,
                            SM_SCALE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                            D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Single-loop packed active-tile variant of _attn_fwd_kernel: eliminates
    empty CTAs when max_seqlen >> mean doc length (e.g. BPE-32k)."""
    tid = tl.program_id(0)
    h = tl.program_id(1)
    seq = tl.load(TSEQ + tid)
    mb = tl.load(TBLK + tid)
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    q_lo = start + mb * BLOCK_M
    hk = h // (HQ // HKV)
    rm = q_lo + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    rn0 = tl.arange(0, BLOCK_N)
    qmask = rm < end
    q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    for n0 in range(start, tl.minimum(q_lo + BLOCK_M, end), BLOCK_N):
        rn = n0 + rn0
        kmask = rn < end
        k = tl.load(K + rn[None, :] * (HKV * D) + hk * D + rd[:, None], mask=kmask[None, :], other=0.0)
        s = tl.dot(q, k) * qk_scale
        s = tl.where((rm[:, None] >= rn[None, :]) & kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None],
                    other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(O + rm[:, None] * (HQ * D) + h * D + rd[None, :], (acc / l_i[:, None]).to(tl.bfloat16),
             mask=qmask[:, None])
    tl.store(LSE + rm * HQ + h, m_i + tl.log2(l_i), mask=qmask)


@triton.jit
def _attn_bwd_dkdv_packed_kernel(Q, K, V, DO, LSE, DELTA, DK, CU, TSEQ, TBLK, stride_v, v_col,
                                 stride_dk, dk_col, dv_col, X, RSTD, KW, COS, SIN, POS, DWK, RS,
                                 SM_SCALE: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
                                 D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                 FUSE_QK: tl.constexpr, SCALE_ROWS: tl.constexpr):
    """Packed active-tile variant of _attn_bwd_dkdv_kernel (no empty CTAs / DWK zero-writes)."""
    HALF: tl.constexpr = D // 2
    tid = tl.program_id(0)
    hk = tl.program_id(1)
    rh = tl.arange(0, HALF)
    pidx = tid * HKV + hk
    seq = tl.load(TSEQ + tid)
    nb = tl.load(TBLK + tid)
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    k_lo = start + nb * BLOCK_N
    rn = k_lo + tl.arange(0, BLOCK_N)
    rd = tl.arange(0, D)
    rm0 = tl.arange(0, BLOCK_M)
    kmask = rn < end
    k = tl.load(K + rn[:, None] * (HKV * D) + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
    v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
    dk = tl.zeros((BLOCK_N, D), tl.float32)
    dv = tl.zeros((BLOCK_N, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    G: tl.constexpr = HQ // HKV
    m_start = start + ((k_lo - start) // BLOCK_M) * BLOCK_M
    for g in tl.static_range(G):
        h = hk * G + g
        for m0 in range(m_start, end, BLOCK_M):
            rm = m0 + rm0
            qmask = rm < end
            q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
            do = tl.load(DO + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
            lse = tl.load(LSE + rm * HQ + h, mask=qmask, other=0.0)
            dl = tl.load(DELTA + rm * HQ + h, mask=qmask, other=0.0)
            pt = tl.exp2(tl.dot(k, tl.trans(q)) * qk_scale - lse[None, :])
            pt = tl.where((rm[None, :] >= rn[:, None]) & qmask[None, :], pt, 0.0)
            dv = tl.dot(pt.to(tl.bfloat16), do, dv)
            dst = pt * (tl.dot(v, tl.trans(do)) - dl[None, :])
            dk = tl.dot(dst.to(tl.bfloat16), q, dk)
    dkb = (dk * SM_SCALE).to(tl.bfloat16)
    if FUSE_QK:
        g1, g2 = tl.split(tl.permute(tl.reshape(dkb.to(tl.float32), (BLOCK_N, 2, HALF)), (0, 2, 1)))
        p1, p2 = _qk_norm_rope_bwd_tile(
            g1, g2, X, (HQ + 2 * HKV) * D, (HQ + hk) * D,
            RSTD, HQ + HKV, HQ + hk, KW, COS, SIN, POS, rn, kmask,
            DK, stride_dk, dk_col + hk * D, RS, HALF=HALF, D=D, SCALE_ROWS=SCALE_ROWS)
        tl.store(DWK + pidx * D + rh, p1)
        tl.store(DWK + pidx * D + HALF + rh, p2)
    else:
        tl.store(DK + dk_col + rn[:, None] * stride_dk + hk * D + rd[None, :], dkb, mask=kmask[:, None])
    if SCALE_ROWS:
        dv = dv * tl.load(RS + rn, mask=kmask, other=0.0)[:, None]
    tl.store(DK + dv_col + rn[:, None] * stride_dk + hk * D + rd[None, :], dv.to(tl.bfloat16),
             mask=kmask[:, None])


@triton.jit
def _attn_bwd_dq_packed_kernel(Q, K, V, O, DO, LSE, DELTA, DQ, CU, TSEQ, TBLK, stride_v, v_col,
                               X, RSTD, QW, COS, SIN, POS, DWQ, RS, SM_SCALE: tl.constexpr,
                               HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, FUSE_QK: tl.constexpr,
                               SCALE_ROWS: tl.constexpr):
    """Packed active-tile variant of _attn_bwd_dq_kernel (no empty CTAs / DWQ zero-writes)."""
    HALF: tl.constexpr = D // 2
    tid = tl.program_id(0)
    h = tl.program_id(1)
    rh = tl.arange(0, HALF)
    pidx = tid * HQ + h
    seq = tl.load(TSEQ + tid)
    mb = tl.load(TBLK + tid)
    start = tl.load(CU + seq)
    end = tl.load(CU + seq + 1)
    q_lo = start + mb * BLOCK_M
    hk = h // (HQ // HKV)
    rm = q_lo + tl.arange(0, BLOCK_M)
    rd = tl.arange(0, D)
    rn0 = tl.arange(0, BLOCK_N)
    qmask = rm < end
    q = tl.load(Q + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    do = tl.load(DO + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    lse = tl.load(LSE + rm * HQ + h, mask=qmask, other=0.0)
    o = tl.load(O + rm[:, None] * (HQ * D) + h * D + rd[None, :], mask=qmask[:, None], other=0.0)
    dl = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + rm * HQ + h, dl, mask=qmask)
    dq = tl.zeros((BLOCK_M, D), tl.float32)
    qk_scale = SM_SCALE * 1.4426950408889634
    for n0 in range(start, tl.minimum(q_lo + BLOCK_M, end), BLOCK_N):
        rn = n0 + rn0
        kmask = rn < end
        k = tl.load(K + rn[:, None] * (HKV * D) + hk * D + rd[None, :], mask=kmask[:, None], other=0.0)
        v = tl.load(V + v_col + rn[:, None] * stride_v + hk * D + rd[None, :], mask=kmask[:, None],
                    other=0.0)
        p = tl.exp2(tl.dot(q, tl.trans(k)) * qk_scale - lse[:, None])
        p = tl.where((rm[:, None] >= rn[None, :]) & kmask[None, :], p, 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - dl[:, None])
        dq = tl.dot(ds.to(tl.bfloat16), k, dq)
    dqb = (dq * SM_SCALE).to(tl.bfloat16)
    if FUSE_QK:
        g1, g2 = tl.split(tl.permute(tl.reshape(dqb.to(tl.float32), (BLOCK_M, 2, HALF)), (0, 2, 1)))
        p1, p2 = _qk_norm_rope_bwd_tile(
            g1, g2, X, (HQ + 2 * HKV) * D, h * D,
            RSTD, HQ + HKV, h, QW, COS, SIN, POS, rm, qmask,
            DQ, (HQ + 2 * HKV) * D, h * D, RS, HALF=HALF, D=D, SCALE_ROWS=SCALE_ROWS)
        tl.store(DWQ + pidx * D + rh, p1)
        tl.store(DWQ + pidx * D + HALF + rh, p2)
    else:
        tl.store(DQ + rm[:, None] * (HQ * D) + h * D + rd[None, :], dqb, mask=qmask[:, None])


def _build_attention_tiles_np(cu: np.ndarray, block_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Pack active (seq_idx, block_idx) tiles in (seq, blk) L2-preserving order."""
    lens = np.diff(cu)
    n_blks = (lens + (block_size - 1)) // block_size
    total_tiles = int(n_blks.sum())
    tseq = np.repeat(np.arange(len(lens), dtype=np.int32), n_blks)
    # Per-segment 0..n_blks[s]-1 without a Python inner loop
    starts = np.cumsum(n_blks) - n_blks
    tblk = (np.arange(total_tiles, dtype=np.int32) - np.repeat(starts.astype(np.int32), n_blks))
    return tseq, tblk


def _triton_attention_fwd(q, k, v_src, v_col, cu_seqlens, max_seqlen, scale, attn_tiles=None):
    """q (T, Hq, D), k (T, Hkv, D) contiguous; v is columns [v_col, v_col + Hkv*D)
    of the contiguous 2-D v_src (e.g. qkv). Kernels get whole tensors plus offsets,
    never views: inductor clones the base of any view a user kernel touches.
    Returns out (T, Hq, D) and the base-2 LSE (T, Hq)."""
    total, n_heads, head_dim = q.shape
    out = torch.empty_like(q)
    lse = torch.empty(total, n_heads, device=q.device, dtype=torch.float32)
    if attn_tiles is not None:
        tseq, tblk = attn_tiles
        _attn_fwd_packed_kernel[(tseq.shape[0], n_heads)](
            q, k, v_src, out, lse, cu_seqlens, tseq, tblk, v_src.stride(0), v_col,
            SM_SCALE=scale, HQ=n_heads, HKV=k.shape[1], D=head_dim,
            BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3)
    else:
        # Adjacent GQA query heads reuse the same document's K/V tiles.
        # Use this order in dQ too, keeping the reduction indices unchanged.
        _attn_fwd_kernel[(triton.cdiv(max_seqlen, 128), n_heads, cu_seqlens.shape[0] - 1)](
            q, k, v_src, out, lse, cu_seqlens, v_src.stride(0), v_col, SM_SCALE=scale, HQ=n_heads,
            HKV=k.shape[1], D=head_dim, BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=3)
    return out, lse


def _triton_attention_bwd(dout, q, k, v_src, v_col, out, lse, cu_seqlens, max_seqlen, scale,
                          dk, dv_dst, dv_col, qk_norm=None, row_scale=None, attn_tiles=None):
    """dv lands in columns [dv_col, dv_col + Hkv*D) of the contiguous 2-D dv_dst
    (e.g. dqkv). Unfused (dk=None): dk lands in dv_dst's columns [0, Hkv*D) and dq
    is returned. With qk_norm = (qkv, rstd, q_w, k_w, cos_table, sin_table,
    position_ids) -- q/k being the rotated, normed heads of that qkv -- the RoPE +
    qk-norm backward runs in the kernels' epilogues: dq and dk land as d(pre-norm)
    in dv_dst's q/k columns and the norm-weight gradients are returned: (dq_w, dk_w).
    row_scale (T,) fp32, fused path only, multiplies every row of dq/dk/dv as stored."""
    total, n_heads, head_dim = q.shape
    n_kv = k.shape[1]
    n_seq = cu_seqlens.shape[0] - 1
    dev = q.device
    delta = torch.empty(total, n_heads, device=dev, dtype=torch.float32)
    fuse = qk_norm is not None
    packed = attn_tiles is not None
    if packed:
        tseq, tblk = attn_tiles
        n_tiles = tseq.shape[0]
        dwk_rows = n_tiles * n_kv
        dwq_rows = n_tiles * n_heads
    else:
        grid_kv = (triton.cdiv(max_seqlen, 128), n_seq, n_kv)
        grid_q = (triton.cdiv(max_seqlen, 128), n_heads, n_seq)
        dwk_rows = grid_kv[0] * n_seq * n_kv
        dwq_rows = grid_q[0] * n_seq * n_heads
    if fuse:
        qkv, rstd, q_w, k_w, cos_table, sin_table, position_ids = qk_norm
        dwk = torch.empty(dwk_rows, head_dim, device=dev, dtype=torch.float32)
        dwq = torch.empty(dwq_rows, head_dim, device=dev, dtype=torch.float32)
        dq = dv_dst
        dk_col = n_heads * head_dim  # d(pre-norm k) columns of dqkv
    else:
        # unfused: dk and dv share one buffer too (kernels take a single mutable output)
        qkv = rstd = q_w = k_w = cos_table = sin_table = position_ids = dwk = dwq = q
        dq = torch.empty_like(q)
        dk_col = 0
        assert dk is None, "the unfused path returns dk in dv_dst's columns [0, Hkv*D)"
        assert row_scale is None
    rs = q if row_scale is None else row_scale
    if packed:
        _attn_bwd_dq_packed_kernel[(n_tiles, n_heads)](
            q, k, v_src, out, dout, lse, delta, dq, cu_seqlens, tseq, tblk, v_src.stride(0), v_col,
            qkv, rstd, q_w, cos_table, sin_table, position_ids, dwq, rs, SM_SCALE=scale,
            HQ=n_heads, HKV=n_kv, D=head_dim, BLOCK_M=128, BLOCK_N=32, FUSE_QK=fuse,
            SCALE_ROWS=row_scale is not None, num_warps=8, num_stages=3)
        _attn_bwd_dkdv_packed_kernel[(n_tiles, n_kv)](
            q, k, v_src, dout, lse, delta, dv_dst, cu_seqlens, tseq, tblk, v_src.stride(0), v_col,
            dv_dst.stride(0), dk_col, dv_col, qkv, rstd, k_w, cos_table, sin_table, position_ids,
            dwk, rs, SM_SCALE=scale, HQ=n_heads, HKV=n_kv, D=head_dim, BLOCK_M=64, BLOCK_N=128,
            FUSE_QK=fuse, SCALE_ROWS=row_scale is not None, num_warps=8, num_stages=2)
    else:
        _attn_bwd_dq_kernel[grid_q](  # also writes delta, read by the dK/dV kernel
            q, k, v_src, out, dout, lse, delta, dq, cu_seqlens, v_src.stride(0), v_col,
            qkv, rstd, q_w, cos_table, sin_table, position_ids, dwq, rs, n_seq, SM_SCALE=scale,
            HQ=n_heads, HKV=n_kv, D=head_dim, BLOCK_M=128, BLOCK_N=32, FUSE_QK=fuse,
            SCALE_ROWS=row_scale is not None, num_warps=8, num_stages=3)
        _attn_bwd_dkdv_kernel[grid_kv](
            q, k, v_src, dout, lse, delta, dv_dst, cu_seqlens, v_src.stride(0), v_col,
            dv_dst.stride(0), dk_col, dv_col, qkv, rstd, k_w, cos_table, sin_table, position_ids,
            dwk, rs, n_seq,
            SM_SCALE=scale, HQ=n_heads, HKV=n_kv, D=head_dim, BLOCK_M=64, BLOCK_N=128,
            FUSE_QK=fuse, SCALE_ROWS=row_scale is not None, num_warps=8, num_stages=2)
    if fuse:
        return dwq.sum(0), dwk.sum(0)
    return dq


QK_ROPE_BLOCK_T = 32


def _qk_norm_rope_fwd(qkv, q_weight, k_weight, cos_table, sin_table, position_ids,
                      n_heads, n_kv_heads, eps):
    """Rotated, normed q (T, Hq, D) and k (T, Hkv, D) from qkv, plus the per-head rstd."""
    total = qkv.shape[0]
    head_dim = cos_table.shape[1]
    q = torch.empty(total, n_heads, head_dim, device=qkv.device, dtype=qkv.dtype)
    k = torch.empty(total, n_kv_heads, head_dim, device=qkv.device, dtype=qkv.dtype)
    rstd = torch.empty(total, n_heads + n_kv_heads, device=qkv.device, dtype=torch.float32)
    _qk_norm_rope_fwd_kernel[(triton.cdiv(total, QK_ROPE_BLOCK_T),)](
        qkv, q_weight, k_weight, cos_table, sin_table, position_ids, q, k, rstd,
        total, qkv.stride(0),
        EPS=eps, HQ=n_heads, HKV=n_kv_heads, D=head_dim, BLOCK_T=QK_ROPE_BLOCK_T,
        num_warps=4,
    )
    return q, k, rstd


class _QKNormRoPEAttention(torch.autograd.Function):
    """qkv (T, (Hq + 2 Hkv) D) -> per-head q/k RMSNorm -> RoPE -> causal varlen
    flash-attn. Replaces two forward and seven backward elementwise kernels:
    pre-norm q/k are read straight out of qkv (no saved copies), the norm and
    RoPE backward run in one pass, and flash-attn writes dv directly into its
    slice of dqkv. Norm weights stay fp32, as in the compiled unfused path."""

    @staticmethod
    def forward(ctx, qkv, q_weight, k_weight, cos_table, sin_table, position_ids,
                cu_seqlens, max_seqlen, n_heads, n_kv_heads, eps, attn_tiles=None):
        total = qkv.shape[0]
        head_dim = cos_table.shape[1]
        q, k, rstd = _qk_norm_rope_fwd(qkv, q_weight, k_weight, cos_table, sin_table,
                                       position_ids, n_heads, n_kv_heads, eps)
        v = qkv[:, (n_heads + n_kv_heads) * head_dim:].view(total, n_kv_heads, head_dim)
        scale = head_dim ** -0.5
        if TRITON_ATTENTION:
            out, lse = _triton_attention_fwd(q, k, qkv, (n_heads + n_kv_heads) * head_dim,
                                             cu_seqlens, max_seqlen, scale, attn_tiles=attn_tiles)
            rng_state = None
        else:
            out, lse, _, rng_state = torch.ops.flash_attn._flash_attn_varlen_forward(
                q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0, scale, True,
            )
        tseq, tblk = attn_tiles if attn_tiles is not None else (None, None)
        ctx.save_for_backward(qkv, q_weight, k_weight, cos_table, sin_table, position_ids,
                              cu_seqlens, q, k, out, lse, rstd, rng_state, tseq, tblk)
        ctx.shape = (n_heads, n_kv_heads, head_dim, max_seqlen, scale, TRITON_ATTENTION)
        return out

    @staticmethod
    def backward(ctx, dout):
        (qkv, q_weight, k_weight, cos_table, sin_table, position_ids,
         cu_seqlens, q, k, out, lse, rstd, rng_state, tseq, tblk) = ctx.saved_tensors
        attn_tiles = (tseq, tblk) if tseq is not None else None
        n_heads, n_kv_heads, head_dim, max_seqlen, scale, triton_attn = ctx.shape
        total = qkv.shape[0]
        dout = dout.contiguous()
        dqkv = torch.empty_like(qkv)
        dk = torch.empty_like(k)
        v_cols = slice((n_heads + n_kv_heads) * head_dim, None)
        v = qkv[:, v_cols].view(total, n_kv_heads, head_dim)
        dv = dqkv[:, v_cols].view(total, n_kv_heads, head_dim)  # attention writes dv in place
        if triton_attn:  # RoPE + qk-norm backward fused into the attention epilogues
            v_col = (n_heads + n_kv_heads) * head_dim
            dq_w, dk_w = _triton_attention_bwd(
                dout, q, k, qkv, v_col, out, lse, cu_seqlens, max_seqlen, scale, None, dqkv, v_col,
                qk_norm=(qkv, rstd, q_weight, k_weight, cos_table, sin_table, position_ids),
                attn_tiles=attn_tiles)
            return (dqkv, dq_w, dk_w, None, None, None, None, None, None, None, None, None)
        else:
            dq = torch.empty_like(q)
            torch.ops.flash_attn._flash_attn_varlen_backward(
                dout, q, k, v, out, lse, dq, dk, dv,
                cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 0.0, scale, True,
                -1, -1, 0.0, None, False, rng_state,
            )
        grid = (triton.cdiv(total, QK_ROPE_BLOCK_T),)
        dw = torch.empty(grid[0], 2, head_dim, device=qkv.device, dtype=torch.float32)
        _qk_norm_rope_bwd_kernel[grid](
            dq, dk, qkv, q_weight, k_weight, cos_table, sin_table, position_ids, rstd,
            dqkv, dw, total, qkv.stride(0), dqkv.stride(0),
            HQ=n_heads, HKV=n_kv_heads, D=head_dim, BLOCK_T=QK_ROPE_BLOCK_T,
            num_warps=4,
        )
        dw = dw.sum(0)
        return (dqkv, dw[0], dw[1], None, None, None, None, None, None, None, None, None)


# --------------------------------------------------------------------------- #
# Attention sub-block with the input RMSNorm folded into the qkv GEMM (Triton)
# --------------------------------------------------------------------------- #
FUSED_NORM_QKV = True  # --no-fused-norm-qkv: separate input RMSNorm + qkv_proj


def _use_fused_norm_qkv(attn, x: torch.Tensor) -> bool:
    d = x.shape[1]
    # Only the whole-row dgrad kernel needs a power-of-two input width.
    # The forward tiles 128 columns and the other backward path uses mm.
    return (FUSED_NORM_QKV and TRITON_ATTENTION and _use_fused_qk_rope(x, attn.head_dim)
            and x.is_contiguous() and d % 64 == 0 and d <= 2048
            and attn.qkv_proj.weight.shape[0] % 128 == 0)


@triton.jit
def _norm_qkv_fwd_kernel(X, WT, QKV, RSTD, T, N, EPS: tl.constexpr, K: tl.constexpr,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         GROUP_M: tl.constexpr):
    """qkv = rstd * (x @ W'^T), W' = W * norm_weight (per input column), rstd =
    rsqrt(mean(x^2) + eps): the input RMSNorm folded into the qkv GEMM. The row sum
    of squares accumulates from the same x tiles the MMA consumes, so x is read once
    and no normalized copy is written. WT is W'^T (K, N), contiguous; the n_tile == 0
    programs also store rstd for the backward."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (rm < T)[:, None]
    a_ptrs = X + rm[:, None] * K + rk[None, :]
    b_ptrs = WT + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m, other=0.0)
        af = a.to(tl.float32)
        ss += tl.sum(af * af, 1)
        acc = tl.dot(a, tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    r = tl.rsqrt(ss / K + EPS)
    tl.store(QKV + rm[:, None] * N + rn[None, :], (acc * r[:, None]).to(tl.bfloat16), mask=m)
    if n_tile == 0:
        tl.store(RSTD + rm, r, mask=rm < T)


@triton.jit
def _norm_dgrad_kernel(G, W, X, RSTD, DH, DX, T, N: tl.constexpr, K: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr,
                       ALIGNED: tl.constexpr, ROUND_P: tl.constexpr):
    """dx = dh + p - (rstd^2 / K) * x * rowsum(x * p), p = G' @ W'.
    G' already includes rstd and W' the RMSNorm gain. Each program
    computes whole rows, including the residual gradient. For the MLP
    keep the bf16 rounding of the standalone p matrix product."""
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, K)
    rr = tl.arange(0, BLOCK_R)
    mask = (rm < T)[:, None]
    acc = tl.zeros((BLOCK_M, K), dtype=tl.float32)
    for j in range(0, N, BLOCK_R):
        g = G + rm[:, None] * N + j + rr[None, :]
        w = W + (j + rr[:, None]) * K + rk[None, :]
        if ALIGNED:
            grad = tl.load(g)
        else:
            grad = tl.load(g, mask=mask, other=0.0)
        acc = tl.dot(grad, tl.load(w), acc)
    off = rm[:, None] * K + rk[None, :]
    if ROUND_P:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    if ALIGNED:
        x = tl.load(X + off)
        r = tl.load(RSTD + rm)
    else:
        x = tl.load(X + off, mask=mask, other=0.0)
        r = tl.load(RSTD + rm, mask=rm < T, other=0.0)
    coef = r * r * tl.sum(x.to(tl.float32) * acc, 1) / K
    if ALIGNED:
        # Reload through L2 after the reduction. Keeping all 64 x 512
        # elements live across it spills the MMA accumulator on GB10.
        x = tl.load(X + off, cache_modifier=".cg")
        out = acc - coef[:, None] * x.to(tl.float32)
        out += tl.load(DH + off).to(tl.float32)
        tl.store(DX + off, out)
    else:
        dh = tl.load(DH + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(DX + off, dh + acc - coef[:, None] * x.to(tl.float32), mask=mask)


def _norm_dgrad(g, w, x, rstd, dh, *, round_p):
    rows, dim = x.shape
    dx = torch.empty_like(x)
    bm = 64 if dim == 512 else 32
    _norm_dgrad_kernel[(triton.cdiv(rows, bm),)](
        g, w, x, rstd, dh, dx, rows, g.shape[1], K=dim,
        BLOCK_M=bm, BLOCK_R=32, ALIGNED=rows % bm == 0, ROUND_P=round_p,
        num_warps=8, num_stages=3)
    return dx


@triton.jit
def _norm_qkv_qk_rope_fwd_kernel(
    X, WT, QKV, RSTD_IN, QW, KW, COS, SIN, POS, QOUT, KOUT, RSTD_QK,
    T_, N, EPS: tl.constexpr, QK_EPS: tl.constexpr, SAVE_QK: tl.constexpr,
    HQ: tl.constexpr, HKV: tl.constexpr, K: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
):
    """_norm_qkv_fwd_kernel with per-head q/k RMSNorm + rotate-half RoPE fused
    into the epilogue (when BLOCK_N == D == 128, each n_tile is one complete head).
    Eliminates re-reading q/k out of QKV."""
    HALF: tl.constexpr = D // 2
    pid = tl.program_id(0)
    num_m = tl.cdiv(T_, BLOCK_M)
    num_n = N // D
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * D + tl.arange(0, D)
    rk = tl.arange(0, BLOCK_K)
    t_mask = rm < T_
    m = t_mask[:, None]
    a_ptrs = X + rm[:, None] * K + rk[None, :]
    b_ptrs = WT + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=m, other=0.0)
        af = a.to(tl.float32)
        ss += tl.sum(af * af, 1)
        acc = tl.dot(a, tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N
    r = tl.rsqrt(ss / K + EPS)
    qkv_bf16 = (acc * r[:, None]).to(tl.bfloat16)
    if SAVE_QK:
        tl.store(QKV + rm[:, None] * N + rn[None, :], qkv_bf16, mask=m)
        if n_tile == 0:
            tl.store(RSTD_IN + rm, r, mask=t_mask)
    else:
        # Validation consumes QOUT, KOUT and V only.
        if n_tile >= HQ + HKV:
            tl.store(QKV + rm[:, None] * N + rn[None, :], qkv_bf16, mask=m)
    if n_tile < HQ + HKV:
        x1, x2 = tl.split(tl.permute(tl.reshape(qkv_bf16.to(tl.float32), (BLOCK_M, 2, HALF)), (0, 2, 1)))
        rh = tl.arange(0, HALF)
        pos = tl.load(POS + rm, mask=t_mask, other=0)
        table = pos[:, None] * D + rh[None, :]
        cos1 = tl.load(COS + table, mask=m, other=0.0)
        cos2 = tl.load(COS + table + HALF, mask=m, other=0.0)
        sin1 = tl.load(SIN + table, mask=m, other=0.0)
        sin2 = tl.load(SIN + table + HALF, mask=m, other=0.0)
        rstd_qk = tl.rsqrt((tl.sum(x1 * x1, 1) + tl.sum(x2 * x2, 1)) / D + QK_EPS)
        if n_tile < HQ:
            w1 = tl.load(QW + rh)
            w2 = tl.load(QW + HALF + rh)
            out_ptrs = QOUT + rm[:, None] * (HQ * D) + n_tile * D + rh[None, :]
        else:
            w1 = tl.load(KW + rh)
            w2 = tl.load(KW + HALF + rh)
            out_ptrs = KOUT + rm[:, None] * (HKV * D) + (n_tile - HQ) * D + rh[None, :]
        n1 = x1 * rstd_qk[:, None] * w1[None, :]
        n2 = x2 * rstd_qk[:, None] * w2[None, :]
        tl.store(out_ptrs, (n1 * cos1 - n2 * sin1).to(tl.bfloat16), mask=m)
        tl.store(out_ptrs + HALF, (n2 * cos2 + n1 * sin2).to(tl.bfloat16), mask=m)
        if SAVE_QK:
            tl.store(RSTD_QK + rm * (HQ + HKV) + n_tile, rstd_qk, mask=t_mask)


NORM_QKV_FWD_CFG = dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)
NORM_QKV_QK_ROPE_FWD_CFG = dict(BLOCK_M=64, BLOCK_K=32, num_warps=4, num_stages=4)
# A whole-row accumulator pays off up to 512 features on GB10.
NORM_QKV_FUSED_DGRAD_MAX_D = 512


class _NormQKVAttention(torch.autograd.Function):
    """h = x + o_proj(attention(qk_norm_rope(qkv_proj(rmsnorm(x))))): the whole
    attention sub-block, so the backward sees dh and folds the input RMSNorm backward
    and the residual-gradient add into the qkv dgrad. The norm weight is folded into
    the qkv weight (W' = W * w, one bf16 rounding of the product) and the normalized
    input is never materialized: the backward keeps x and its rstd, and with G' =
    rstd * dqkv the qkv weight gradient is the plain GEMM dW' = G'^T @ x. o_proj and
    that GEMM are ordinary torch ops (inductor picks the kernels)."""

    @staticmethod
    def forward(ctx, x, norm_w, w_qkv, q_weight, k_weight, w_o, cos_table, sin_table,
                position_ids, cu_seqlens, max_seqlen, n_heads, n_kv_heads, eps, qk_eps,
                attn_tiles, save_qk):
        T_, D = x.shape
        N = w_qkv.shape[0]
        head_dim = cos_table.shape[1]
        wp = (w_qkv * norm_w).to(torch.bfloat16)
        qkv = torch.empty(T_, N, device=x.device, dtype=torch.bfloat16)
        rstd_in = torch.empty(T_, device=x.device, dtype=torch.float32)
        if head_dim == 128 and N == (n_heads + 2 * n_kv_heads) * 128:
            q = torch.empty(T_, n_heads, head_dim, device=x.device, dtype=x.dtype)
            k = torch.empty(T_, n_kv_heads, head_dim, device=x.device, dtype=x.dtype)
            rstd = torch.empty(T_, n_heads + n_kv_heads, device=x.device, dtype=torch.float32)
            # For the larger projection, finish a row tile before moving on.
            cfg = dict(NORM_QKV_QK_ROPE_FWD_CFG, GROUP_M=1 if D >= 1024 else 8)
            _norm_qkv_qk_rope_fwd_kernel[(triton.cdiv(T_, cfg["BLOCK_M"]) * (N // 128),)](
                x, wp.t().contiguous(), qkv, rstd_in, q_weight, k_weight, cos_table, sin_table,
                position_ids, q, k, rstd, T_, N, EPS=eps, QK_EPS=qk_eps, SAVE_QK=save_qk,
                HQ=n_heads, HKV=n_kv_heads, K=D, D=128, **cfg)
        else:
            cfg = NORM_QKV_FWD_CFG
            _norm_qkv_fwd_kernel[(triton.cdiv(T_, cfg["BLOCK_M"]) * (N // cfg["BLOCK_N"]),)](
                x, wp.t().contiguous(), qkv, rstd_in, T_, N, EPS=eps, K=D, **cfg)
            q, k, rstd = _qk_norm_rope_fwd(qkv, q_weight, k_weight, cos_table, sin_table,
                                           position_ids, n_heads, n_kv_heads, qk_eps)
        scale = head_dim ** -0.5
        out, lse = _triton_attention_fwd(q, k, qkv, (n_heads + n_kv_heads) * head_dim,
                                         cu_seqlens, max_seqlen, scale, attn_tiles=attn_tiles)
        wo = w_o.to(torch.bfloat16)
        h = x + out.view(T_, n_heads * head_dim) @ wo.t()
        tseq, tblk = attn_tiles if attn_tiles is not None else (None, None)
        ctx.save_for_backward(x, norm_w, w_qkv, wp, rstd_in, qkv, q_weight, k_weight,
                              cos_table, sin_table, position_ids, cu_seqlens, q, k, out, lse,
                              rstd, wo, tseq, tblk)
        ctx.shape = (n_heads, n_kv_heads, head_dim, max_seqlen, scale)
        return h

    @staticmethod
    def backward(ctx, dh):
        (x, norm_w, w_qkv, wp, rstd_in, qkv, q_weight, k_weight, cos_table, sin_table,
         position_ids, cu_seqlens, q, k, out, lse, rstd, wo, tseq, tblk) = ctx.saved_tensors
        attn_tiles = (tseq, tblk) if tseq is not None else None
        n_heads, n_kv_heads, head_dim, max_seqlen, scale = ctx.shape
        T_, D = x.shape
        N = qkv.shape[1]
        dh = dh.contiguous()
        out2 = out.view(T_, n_heads * head_dim)
        dout = (dh @ wo).view(T_, n_heads, head_dim)
        dwo = dh.t() @ out2
        dqkv = torch.empty_like(qkv)  # holds G' = rstd_in * dqkv
        v_col = (n_heads + n_kv_heads) * head_dim
        dq_w, dk_w = _triton_attention_bwd(
            dout, q, k, qkv, v_col, out, lse, cu_seqlens, max_seqlen, scale, None, dqkv, v_col,
            qk_norm=(qkv, rstd, q_weight, k_weight, cos_table, sin_table, position_ids),
            row_scale=rstd_in, attn_tiles=attn_tiles)
        if D <= NORM_QKV_FUSED_DGRAD_MAX_D and (D & (D - 1)) == 0:
            dx = _norm_dgrad(dqkv, wp, x, rstd_in, dh, round_p=False)
        else:  # same math as a GEMM + one compiled norm-backward pass (see the constant)
            p = (dqkv @ wp).float()
            xf = x.float()
            coef = rstd_in * rstd_in * (xf * p).sum(-1) / D
            dx = (dh.float() + p - coef[:, None] * xf).to(x.dtype)
        dwp = (dqkv.t() @ x).float()
        return (dx, (dwp * w_qkv).sum(0), dwp * norm_w, dq_w, dk_w, dwo.float(),
                None, None, None, None, None, None, None, None, None, None, None)


# --------------------------------------------------------------------------- #
# fp8 MLP sub-block (Triton): RMSNorm -> SwiGLU MLP -> residual, fp8 storage
# --------------------------------------------------------------------------- #
FP8_MLP = False  # --fp8-mlp: dense MLPs and MoE experts keep activations/grads in fp8 while training

# Per-layer fp8 state (MLP buffers fp8_scale / fp8_amax, one slot per tensor):
#   0 = x (normed MLP input, e4m3), 1 = gu (gate/up pre-activation, e4m3),
#   2 = h (SwiGLU output, e4m3),    3 = d_gu (its gradient, e5m2),
#   4 = dy (gradient of the sub-block output, e5m2; quantized in registers).
# Scales are delayed: each step quantizes with powers of two derived from the
# previous step's amax, less a per-site headroom; the kernels record this step's
# amax of the UNquantized values with atomic max. fp8_update_scales() rolls them
# and marks the slot seeded (fp8_seeded); until then its scale is the initial 1.
# Headroom is how far (in binades) this step's values may exceed last step's amax
# before they saturate. e4m3 spans ~17 binades, so the forward sites keep one.
# e5m2 spans ~30 at the same relative precision in each, and gradients spike:
# one batch can raise d_gu / dy by 10^3-10^4x in the low layers, which one binade
# clipped to a fraction of the true gradient. Twelve stores spikes up to 4096x
# unclipped; more starts to underflow the step after a spike (scale set by it).
FP8_SITE_MAX = (448.0, 448.0, 448.0, 57344.0, 57344.0)
FP8_HEADROOM_BINADES = (1, 1, 1, 12, 12)


def _use_fp8_mlp(block, h: torch.Tensor) -> bool:
    if not (FP8_MLP and block.training and not block.is_sparse and triton is not None
            and h.is_cuda and h.dtype == torch.bfloat16):
        return False  # checked first: sparse blocks' mlp has no down_proj
    d, inter = h.shape[1], block.mlp.down_proj.weight.shape[1]
    # Only the norm kernels pad their feature tile. The GEMM grids
    # need full 128-column tiles in both projections.
    return d % 128 == 0 and (d <= 2048 or (d & (d - 1)) == 0) and inter % 128 == 0


_FP8_CONST_CACHE: dict = {}


@torch.no_grad()
def fp8_update_scales(model: nn.Module) -> None:
    """Roll every fp8 MLP / expert block's recorded amax into next step's scales."""
    mods = [m for m in model.modules() if isinstance(m, (MLP, Experts))]
    if not mods:
        return
    dev = mods[0].fp8_scale.device
    consts = _FP8_CONST_CACHE.get(dev)
    if consts is None:
        consts = (
            torch.tensor(FP8_SITE_MAX, device=dev, dtype=torch.float32),
            torch.tensor(FP8_HEADROOM_BINADES, device=dev, dtype=torch.float32),
        )
        _FP8_CONST_CACHE[dev] = consts
    fmax, headroom = consts
    scales = [m.fp8_scale for m in mods]
    amaxes = [m.fp8_amax for m in mods]
    amax = torch.stack(amaxes)
    scale = torch.stack(scales)
    new = torch.exp2(torch.floor(torch.log2(fmax / amax.clamp(min=1e-30))) - headroom)
    pos = amax > 0
    upd = torch.where(pos, new, scale)
    torch._foreach_copy_(scales, list(upd.unbind(0)))
    for i, m in enumerate(mods):
        m.fp8_seeded.logical_or_(pos[i])
    torch._foreach_zero_(amaxes)


@torch.no_grad()
def fp8_unseeded_gradients(model: nn.Module) -> tuple[bool, bool]:
    """(waiting, recorded) over the fp8 blocks in use whose gradient scales were never set.

    waiting: there are such blocks. recorded: one of them has a gradient amax recorded,
    i.e. the backward pass that just ran quantized its gradients at the initial unit scale
    (typically flushing all of them to zero) but did measure them."""
    blocks = [m for m in model.modules() if isinstance(m, (MLP, Experts))]
    if not blocks:
        return False, False
    seeded = torch.stack([m.fp8_seeded for m in blocks])
    amax = torch.stack([m.fp8_amax for m in blocks])
    unseeded = seeded[:, :3].any(1, keepdim=True) & ~seeded[:, 3:]
    return bool(unseeded.any()), bool((unseeded & (amax[:, 3:] > 0)).any())


def _fp8_quantize_weight(w: torch.Tensor):
    """Per-tensor e4m3 copy of an fp32 master weight (just-in-time pow2 scale)."""
    q = torch.exp2(torch.floor(torch.log2(448.0 / w.detach().abs().amax().clamp(min=1e-30))))
    return (w.detach() * q).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), q


@triton.jit
def _fp8_norm_quant_kernel(H, NW, X8, X8T, RSTD, SC, AMAX, T,
                           EPS: tl.constexpr, D: tl.constexpr, PAD_D: tl.constexpr, BLOCK_T: tl.constexpr):
    """x8 = e4m3(rmsnorm(h) * w * scale_x), written row-major for the forward GEMM and
    transposed (token-contiguous) for the weight gradient, whose fp8 MMA wants its
    reduction dim contiguous; rstd kept for the backward."""
    rt = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    rd = tl.arange(0, PAD_D)
    m = (rt < T)[:, None] & (rd < D)[None, :]
    h = tl.load(H + rt[:, None] * D + rd[None, :], mask=m, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, 1) / D + EPS)
    n = h * rstd[:, None] * tl.load(NW + rd, mask=rd < D, other=0.0)[None, :]
    q = tl.load(SC)
    x8 = tl.clamp(n * q, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(X8 + rt[:, None] * D + rd[None, :], x8, mask=m)
    tl.store(X8T + rd[None, :] * T + rt[:, None], x8, mask=m)
    tl.store(RSTD + rt, rstd, mask=rt < T)
    tl.atomic_max(AMAX, tl.max(tl.abs(n)))


@triton.jit
def _fp8_swiglu_fwd_kernel(X8, W8, SC, WS, GU8, H8, HT8, AMAX, T, K, I,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                           GROUP_M: tl.constexpr):
    """gu = x8 @ W8^T (fp8 MMA, fp32 acc); g, u rounded to bf16 as in the bf16 path;
    h = silu(g) * u; gu and h stored e4m3."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BLOCK_M)
    num_n = tl.cdiv(I, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (rm < T)[:, None]
    x_ptrs = X8 + rm[:, None] * K + rk[None, :]
    wg_ptrs = W8 + rn[None, :] * K + rk[:, None]
    wu_ptrs = wg_ptrs + I * K
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m, other=0.0)
        acc_g = tl.dot(x, tl.load(wg_ptrs), acc_g)
        acc_u = tl.dot(x, tl.load(wu_ptrs), acc_u)
        x_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K
    deq = 1.0 / (tl.load(SC) * tl.load(WS))
    g = (acc_g * deq).to(tl.bfloat16).to(tl.float32)
    u = (acc_u * deq).to(tl.bfloat16).to(tl.float32)
    h = g * tl.sigmoid(g) * u
    q_gu = tl.load(SC + 1)
    q_h = tl.load(SC + 2)
    gu_ptrs = GU8 + rm[:, None] * (2 * I) + rn[None, :]
    tl.store(gu_ptrs, tl.clamp(g * q_gu, -448.0, 448.0).to(tl.float8e4nv), mask=m)
    tl.store(gu_ptrs + I, tl.clamp(u * q_gu, -448.0, 448.0).to(tl.float8e4nv), mask=m)
    h8 = tl.clamp(h * q_h, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(H8 + rm[:, None] * I + rn[None, :], h8, mask=m)
    if HT8 is not None:
        tl.store(HT8 + rn[None, :] * T + rm[:, None], h8, mask=m)
    tl.atomic_max(AMAX + 1, tl.maximum(tl.max(tl.abs(g)), tl.max(tl.abs(u))))
    tl.atomic_max(AMAX + 2, tl.max(tl.abs(h)))


@triton.jit
def _fp8_down_fwd_kernel(H8, WD8, RES, Y, SC, WS, T, N, K,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         GROUP_M: tl.constexpr):
    """y = res + h8 @ Wd8^T (fp8 MMA), residual add fused into the epilogue."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (rm < T)[:, None]
    a_ptrs = H8 + rm[:, None] * K + rk[None, :]
    b_ptrs = WD8 + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        acc = tl.dot(tl.load(a_ptrs, mask=m, other=0.0), tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    out = (acc / (tl.load(SC + 2) * tl.load(WS + 1))).to(tl.bfloat16).to(tl.float32)
    off = rm[:, None] * N + rn[None, :]
    res = tl.load(RES + off, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + off, (res + out).to(tl.bfloat16), mask=m)


@triton.jit
def _fp8_down_dgrad_swiglu_kernel(DY, WD, GU8, DGU8, DGT8, SC, AMAX, T, K, I,
                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                  BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    """dh = dy @ Wd (bf16 MMA: at K = d an in-register e5m2 cast of dy costs more than
    the fp8 MMA saves; dh is never stored); the SwiGLU backward runs in the epilogue
    against the fp8 gu and writes d_gu once, in e5m2. Also records dy's amax for the
    fp8 down-proj weight gradient."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BLOCK_M)
    num_n = tl.cdiv(I, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (rm < T)[:, None]
    a_ptrs = DY + rm[:, None] * K + rk[None, :]
    b_ptrs = WD + rk[:, None] * I + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dy_amax = 0.0
    for _ in range(0, K, BLOCK_K):
        dy = tl.load(a_ptrs, mask=m, other=0.0)
        if n_tile == 0:  # every n tile reads the same dy rows; one column records the amax
            dy_amax = tl.maximum(dy_amax, tl.max(tl.abs(dy.to(tl.float32))))
        acc = tl.dot(dy, tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * I
    if n_tile == 0:
        tl.atomic_max(AMAX + 4, dy_amax)
    dh = acc.to(tl.bfloat16).to(tl.float32)
    s_gu = 1.0 / tl.load(SC + 1)
    q = tl.load(SC + 3)
    gu_ptrs = GU8 + rm[:, None] * (2 * I) + rn[None, :]
    g = tl.load(gu_ptrs, mask=m, other=0.0).to(tl.float32) * s_gu
    u = tl.load(gu_ptrs + I, mask=m, other=0.0).to(tl.float32) * s_gu
    sig = tl.sigmoid(g)
    d_gate = dh * u * (sig * (1.0 + g * (1.0 - sig)))
    d_up = dh * g * sig
    out_ptrs = DGU8 + rm[:, None] * (2 * I) + rn[None, :]
    dg8 = tl.clamp(d_gate * q, -57344.0, 57344.0).to(tl.float8e5)
    du8 = tl.clamp(d_up * q, -57344.0, 57344.0).to(tl.float8e5)
    tl.store(out_ptrs, dg8, mask=m)
    tl.store(out_ptrs + I, du8, mask=m)
    if DGT8 is not None:
        tr = DGT8 + rn[None, :] * T + rm[:, None]
        tl.store(tr, dg8, mask=m)
        tl.store(tr + I * T, du8, mask=m)
    tl.atomic_max(AMAX + 3, tl.maximum(tl.max(tl.abs(d_gate)), tl.max(tl.abs(d_up))))


@triton.jit
def _fp8_mm_kernel(A, B, OUT, SA, SB, M, N, K, stride_am, stride_ak, stride_bk, stride_bn,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr):
    """OUT = (A @ B) / (SA * SB): fp8 operands at arbitrary strides, quantization scales
    SA/SB undone in the epilogue (gate_up dgrad d_gu @ W, and wgrad d_gu^T @ x with A
    read transposed)."""
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    gsz = tl.minimum(num_m - first_m, GROUP_M)
    m_tile = first_m + (pid % group) % gsz
    n_tile = (pid % group) // gsz
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = B + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + rk) < K
        a = tl.load(a_ptrs, mask=(rm < M)[:, None] & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    deq = 1.0 / (tl.load(SA) * tl.load(SB))
    tl.store(OUT + rm[:, None] * N + rn[None, :], (acc * deq).to(OUT.dtype.element_ty),
             mask=(rm < M)[:, None])


@triton.jit
def _fp8_norm_bwd_kernel(H, RSTD, DXN, DY, NW, DH, DNW, T,
                         D: tl.constexpr, PAD_D: tl.constexpr, BLOCK_T: tl.constexpr):
    """dh = dy + rmsnorm backward of dxn; per-program partial norm-weight grads."""
    pid = tl.program_id(0)
    rt = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    rd = tl.arange(0, PAD_D)
    m = (rt < T)[:, None] & (rd < D)[None, :]
    off = rt[:, None] * D + rd[None, :]
    h = tl.load(H + off, mask=m, other=0.0).to(tl.float32)
    r = tl.load(RSTD + rt, mask=rt < T, other=0.0)
    g = tl.load(DXN + off, mask=m, other=0.0).to(tl.float32)
    gw = g * tl.load(NW + rd, mask=rd < D, other=0.0)[None, :]
    s = tl.sum(gw * h, 1)
    dh = gw * r[:, None] - h * (s * r * r * r * (1.0 / D))[:, None]
    dh += tl.load(DY + off, mask=m, other=0.0).to(tl.float32)
    tl.store(DH + off, dh.to(tl.bfloat16), mask=m)
    tl.store(DNW + pid * D + rd, tl.sum(g * (h * r[:, None]), 0), mask=rd < D)


@triton.jit
def _fp8_wgrad_kernel(A, B, OUT, SA, SB, T, MA, NB, ROWS_PER_SPLIT,
                      A_BF16: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_M: tl.constexpr,
                      BLOCK_N: tl.constexpr):
    """OUT[split, m, n] = sum_{t in split} A[t, m] B[t, n] / (SA * SB): weight gradients
    reduced over tokens. Row tiles are loaded contiguously and transposed in registers;
    a bf16 A (dy) is quantized to e5m2 in registers with scale SA. Splits over tokens are
    summed by the caller (deterministic)."""
    pid = tl.program_id(0)
    split = tl.program_id(1)
    num_n = tl.cdiv(NB, BLOCK_N)
    rm = (pid // num_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (pid % num_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    qa = tl.load(SA)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    r_end = tl.minimum((split + 1) * ROWS_PER_SPLIT, T)
    for r0 in range(split * ROWS_PER_SPLIT, r_end, BLOCK_R):
        rows = r0 + rr
        rmask = (rows < r_end)[:, None]
        a = tl.load(A + rows[:, None] * MA + rm[None, :], mask=rmask, other=0.0)
        if A_BF16:
            a = tl.clamp(a.to(tl.float32) * qa, -57344.0, 57344.0).to(tl.float8e5)
        b = tl.load(B + rows[:, None] * NB + rn[None, :], mask=rmask, other=0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    tl.store(OUT + split * MA * NB + rm[:, None] * NB + rn[None, :], acc / (qa * tl.load(SB)))


def _fp8_wgrad(a, b, sa, sb, a_bf16, *, BLOCK_R=64, BLOCK_M=128, BLOCK_N=128, splits=2,
               num_warps=4, num_stages=3):
    T_, MA = a.shape
    NB = b.shape[1]
    rows = triton.cdiv(triton.cdiv(T_, splits), BLOCK_R) * BLOCK_R
    out = torch.empty(splits, MA, NB, device=a.device, dtype=torch.float32)
    _fp8_wgrad_kernel[((MA // BLOCK_M) * (NB // BLOCK_N), splits)](
        a, b, out, sa, sb, T_, MA, NB, rows, A_BF16=a_bf16,
        BLOCK_R=BLOCK_R, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps, num_stages=num_stages)
    return out.sum(0) if splits > 1 else out[0]


@triton.jit
def _fp8_quantize_dy_transposed_kernel(DY, DYT, Q, D: tl.constexpr, T: tl.constexpr,
                                       BM: tl.constexpr, BN: tl.constexpr):
    """Fuse dy's e5m2 conversion and transpose for the down weight gradient."""
    pid = tl.program_id(0)
    n = pid % (D // BN) * BN + tl.arange(0, BN)
    m = pid // (D // BN) * BM + tl.arange(0, BM)
    dy = tl.load(DY + m[:, None] * D + n[None, :]).to(tl.float32) * tl.load(Q)
    tl.store(DYT + n[None, :] * T + m[:, None], tl.clamp(dy, -57344.0, 57344.0).to(tl.float8e5))


class _FP8MLPBlock(torch.autograd.Function):
    """y = h + down(SwiGLU(gate_up(rmsnorm(h)))) with every large MLP activation and
    activation gradient stored in fp8 (x, gu, h: e4m3; d_gu: e5m2) and fp8 MMAs for
    every GEMM but the down-proj dgrad (bf16 dy; the down-proj wgrad quantizes dy to
    e5m2 in registers). Master weights stay fp32 (quantized per call); weight and
    norm-weight grads are fp32."""

    @staticmethod
    def forward(ctx, h, norm_w, w_gu, w_down, scale, amax, eps):
        T_, D = h.shape
        I = w_down.shape[1]
        dev = h.device
        x8 = torch.empty(T_, D, device=dev, dtype=torch.float8_e4m3fn)
        x8t = torch.empty(D, T_, device=dev, dtype=torch.float8_e4m3fn)
        rstd = torch.empty(T_, device=dev, dtype=torch.float32)
        # Bound register use at wide and non-power-of-two shapes.
        pad_d = triton.next_power_of_2(D)
        fwd_rows = min(32, max(1, 32768 // pad_d))
        _fp8_norm_quant_kernel[(triton.cdiv(T_, fwd_rows),)](
            h, norm_w, x8, x8t, rstd, scale, amax, T_, EPS=eps,
            D=D, PAD_D=pad_d, BLOCK_T=fwd_rows, num_warps=8)
        w8, q_gu = _fp8_quantize_weight(w_gu)
        wd8, q_d = _fp8_quantize_weight(w_down)
        wscale = torch.stack((q_gu, q_d)).float()
        gu8 = torch.empty(T_, 2 * I, device=dev, dtype=torch.float8_e4m3fn)
        h8 = torch.empty(T_, I, device=dev, dtype=torch.float8_e4m3fn)
        # For wide projections cuBLAS wins on both weight gradients if both
        # operands are contiguous along T. Write the second layout while
        # each tile is in registers. Save only the transposed h8 for backward.
        transposed = D >= 768 and T_ % 64 == 0
        h8t = torch.empty(I, T_, device=dev, dtype=h8.dtype) if transposed else None
        _fp8_swiglu_fwd_kernel[(triton.cdiv(T_, 128) * (I // 64),)](
            x8, w8, scale, wscale, gu8, h8, h8t, amax, T_, D, I,
            BLOCK_M=128, BLOCK_N=64, BLOCK_K=64, GROUP_M=8, num_warps=4, num_stages=4)
        y = torch.empty_like(h)
        _fp8_down_fwd_kernel[(triton.cdiv(T_, 128) * (D // 64),)](
            h8, wd8, h, y, scale, wscale, T_, D, I,
            BLOCK_M=128, BLOCK_N=64, BLOCK_K=128, GROUP_M=8, num_warps=4, num_stages=3)
        # fp8 MMA wants K-contiguous operands: the dgrad's B is W8^T (tiny, copied here)
        ctx.save_for_backward(h, norm_w, w_down.to(torch.bfloat16), x8t, rstd,
                              w8.t().contiguous(), wscale, gu8, h8t if transposed else h8, scale, amax)
        ctx.transposed = transposed
        return y

    @staticmethod
    def backward(ctx, dy):
        h, norm_w, wd, x8t, rstd, w8t, wscale, gu8, h8, scale, amax = ctx.saved_tensors
        dy = dy.contiguous()
        T_, D = h.shape
        I = wd.shape[1]
        dev = h.device
        dgu8 = torch.empty(T_, 2 * I, device=dev, dtype=torch.float8_e5m2)
        dgu8t = torch.empty(2 * I, T_, device=dev, dtype=dgu8.dtype) if ctx.transposed else None
        _fp8_down_dgrad_swiglu_kernel[(triton.cdiv(T_, 64) * (I // 64),)](
            dy, wd, gu8, dgu8, dgu8t, scale, amax, T_, D, I,
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=4)
        # plain fp8 GEMM, no epilogue: cuBLAS beats the Triton kernel here (1.07 vs 1.42 ms)
        dxn = torch._scaled_mm(dgu8, w8t.t(), scale_a=1.0 / scale[3], scale_b=1.0 / wscale[0],
                               out_dtype=torch.bfloat16, use_fast_accum=False)
        dh = torch.empty_like(h)
        pad_d = triton.next_power_of_2(D)
        bwd_rows = min(16, max(1, 16384 // pad_d))
        n_prog = triton.cdiv(T_, bwd_rows)
        dnw = torch.empty(n_prog, D, device=dev, dtype=torch.float32)
        _fp8_norm_bwd_kernel[(n_prog,)](
            h, rstd, dxn, dy, norm_w, dh, dnw, T_,
            D=D, PAD_D=pad_d, BLOCK_T=bwd_rows, num_warps=8)
        if ctx.transposed:
            dy8t = torch.empty(D, T_, device=dev, dtype=torch.float8_e5m2)
            _fp8_quantize_dy_transposed_kernel[(T_ // 64 * (D // 128),)](
                dy, dy8t, scale[4:], D, T_, 64, 128, num_warps=4)
            dwd = torch._scaled_mm(dy8t, h8.t(), scale_a=1.0 / scale[4], scale_b=1.0 / scale[2],
                                    out_dtype=torch.float32, use_fast_accum=False)
            dwgu = torch._scaled_mm(dgu8t, x8t.t(), scale_a=1.0 / scale[3], scale_b=1.0 / scale[0],
                                     out_dtype=torch.float32, use_fast_accum=False)
        else:
            dwd = _fp8_wgrad(dy, h8, scale[4:], scale[2:], True, BLOCK_R=32)
            dwgu = torch.empty(2 * I, D, device=dev, dtype=torch.float32)
            _fp8_mm_kernel[((2 * I) // 128 * (D // 128),)](  # d_gu^T @ x8, A read transposed
                dgu8, x8t, dwgu, scale[3:], scale[0:], 2 * I, D, T_, 1, 2 * I, 1, T_,
                BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, GROUP_M=8, num_warps=4, num_stages=3)
        return dh, dnw.sum(0), dwgu, dwd, None, None, None


# --------------------------------------------------------------------------- #
# fp8 MoE experts (Triton): grouped versions of the _FP8MLPBlock kernels
# --------------------------------------------------------------------------- #
def _use_fp8_moe(experts, x: torch.Tensor) -> bool:
    if not (FP8_MLP and experts.training and triton is not None and x.is_cuda
            and x.dtype == torch.bfloat16):
        return False
    d, inter = experts.hidden_dim, experts.intermediate_dim
    return d % 128 == 0 and (d <= 2048 or (d & (d - 1)) == 0) and inter % 32 == 0


@triton.jit
def _scheduled_tile(META, pid, N: tl.constexpr, BN: tl.constexpr):
    base = pid // (N // BN) * 3
    e = tl.load(META + base)
    start = tl.load(META + base + 1)
    count = tl.load(META + base + 2)
    return count > 0, e, start, count, 0, pid % (N // BN)


@triton.jit
def _expert_range(OFFS, slot, E: tl.constexpr, BM: tl.constexpr):
    """Reserve floor(end/BM) - floor(start/BM) + 1 slots per expert.
    These cover ceil((end - start)/BM) tiles and fit in the existing
    ceil(R/BM) + E grid. Search all boundaries in parallel."""
    if E == 1:
        return 0, 0, tl.load(OFFS), slot
    else:
        idx = tl.arange(0, triton.next_power_of_2(E))
        ends = tl.load(OFFS + idx, mask=idx < E, other=0)
        passed = (idx < E) & ((ends // BM + idx + 1) <= slot)
        expert = tl.sum(passed.to(tl.int32), 0)
        start = tl.load(OFFS + expert - 1, mask=expert > 0, other=0)
        end = tl.load(OFFS + expert, mask=expert < E, other=0)
        return expert, start, end, slot - (start // BM + expert)


@triton.jit
def _token_keys(OFFS, TOK, PLAN, KEYS, E: tl.constexpr, BM: tl.constexpr,
                GROUP: tl.constexpr, STRIPES: tl.constexpr):
    # Sort one descriptor per populated row tile.
    # The router's stable sort preserves token order within an expert.
    pid = tl.program_id(0)
    expert, start, end, rel = _expert_range(OFFS, pid, E, BM)
    row = start + rel * BM
    count = tl.maximum(0, end - row)
    mid = row + tl.minimum(BM, count) // 2
    token = tl.load(TOK + mid, mask=count > 0, other=0).to(tl.int32)
    # Gather inputs for a small bank at a time to keep its weights
    # hot. For scatter, keep updates of the same output rows together.
    key = (expert // GROUP * STRIPES + token // 384) * E + expert
    tl.store(KEYS + pid, tl.where(count > 0, key, 0x7fffffff))
    tl.store(PLAN + 3 * pid, expert)
    tl.store(PLAN + 3 * pid + 1, row)
    tl.store(PLAN + 3 * pid + 2, count)


def _expert_schedule(offs, tokens, bm, group=16):
    """Visit expert tiles in token order for high fanout. Include at most
    one padding entry per expert to keep the grid independent of routing.
    """
    slots = triton.cdiv(tokens.numel(), bm) + offs.numel()
    keys = torch.empty(slots, device=offs.device, dtype=torch.int32)
    plan = torch.empty((slots, 3), device=offs.device, dtype=torch.int32)
    _token_keys[(slots,)](offs, tokens, plan, keys, offs.numel(), bm, group,
                           triton.cdiv(tokens.numel(), 384), num_warps=1)
    return plan[torch.argsort(keys)]


def _schedule_experts(down, top_k, rows):
    experts, dim, inter = down.shape
    return (top_k >= 8 and 32 <= experts <= 256 and dim <= 512 and dim % 128 == 0
            and inter <= 256 and rows >= 8192)


# A scatter pass can keep about 12 MiB of weights live on GB10. Split
# larger projections into two independent halves along the output axis.
_SCATTER_BANK_BYTES = 12 * 1024**2


def _can_scatter(w):
    return w.numel() * w.element_size() <= 2 * _SCATTER_BANK_BYTES


def _scatter_plan(offs, tokens, down):
    # Use the ordered reduction for deterministic algorithms. With large
    # weight banks, visiting all experts for each token range costs more
    # in cache misses than materializing the intermediate rows.
    if _can_scatter(down) and not torch.are_deterministic_algorithms_enabled():
        return _expert_schedule(offs, tokens, 64, offs.numel())
    return None


@triton.jit
def _expert_tile(OFFS, pid, N, E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                 GROUP_M: tl.constexpr):
    num_n = tl.cdiv(N, BLOCK_N)
    expert, start, end, slot = _expert_range(OFFS, pid // num_n, E, BLOCK_M)
    rows = end - start
    n_m = tl.cdiv(rows, BLOCK_M)
    first_m = slot // GROUP_M * GROUP_M
    gsz = tl.maximum(1, tl.minimum(n_m - first_m, GROUP_M))
    local = (slot % GROUP_M) * num_n + pid % num_n
    return (slot < n_m) & (expert < E), expert, start, rows, first_m + local % gsz, local // gsz


@triton.jit
def _fp8_moe_quant_kernel(X, X8, SC, AMAX, N,
                           BLOCK: tl.constexpr):
    """Quantize each input once before looking up routed rows."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + off, mask=off < N, other=0.0).to(tl.float32)
    x8 = tl.clamp(x * tl.load(SC), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(X8 + off, x8, mask=off < N)
    tl.atomic_max(AMAX, tl.max(tl.abs(x)))


@triton.jit
def _fp8_moe_swiglu_fwd_kernel(X8, TOK, W8, OFFS, SC, WS, GU8, H8, AMAX, K, I,
                               E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                               BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr, PLAN):
    """Per expert e: gu = x8 @ W8[e]^T (fp8 MMA); SwiGLU epilogue; gu, h stored e4m3."""
    if PLAN is not None:
        found, expert, row_start, rows_e, m_tile, n_tile = _scheduled_tile(PLAN, tl.program_id(0), I, BLOCK_N)
    else:
        found, expert, row_start, rows_e, m_tile, n_tile = _expert_tile(
            OFFS, tl.program_id(0), I, E, BLOCK_M, BLOCK_N, GROUP_M)
    if not found:
        return
    lm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (lm < rows_e)[:, None]
    rows = row_start + lm
    token = tl.load(TOK + rows, mask=lm < rows_e, other=0).to(tl.int32)
    x_ptrs = X8 + token[:, None] * K + rk[None, :]
    wg_ptrs = W8 + expert * (2 * I * K) + rn[None, :] * K + rk[:, None]
    wu_ptrs = wg_ptrs + I * K
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        x = tl.load(x_ptrs, mask=m, other=0.0)
        acc_g = tl.dot(x, tl.load(wg_ptrs), acc_g)
        acc_u = tl.dot(x, tl.load(wu_ptrs), acc_u)
        x_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K
    deq = 1.0 / (tl.load(SC) * tl.load(WS + expert))
    g = (acc_g * deq).to(tl.bfloat16).to(tl.float32)
    u = (acc_u * deq).to(tl.bfloat16).to(tl.float32)
    h = g * tl.sigmoid(g) * u
    q_gu = tl.load(SC + 1)
    q_h = tl.load(SC + 2)
    gu_ptrs = GU8 + rows[:, None] * (2 * I) + rn[None, :]
    tl.store(gu_ptrs, tl.clamp(g * q_gu, -448.0, 448.0).to(tl.float8e4nv), mask=m)
    tl.store(gu_ptrs + I, tl.clamp(u * q_gu, -448.0, 448.0).to(tl.float8e4nv), mask=m)
    tl.store(H8 + rows[:, None] * I + rn[None, :], tl.clamp(h * q_h, -448.0, 448.0).to(tl.float8e4nv), mask=m)
    tl.atomic_max(AMAX + 1, tl.maximum(tl.max(tl.abs(g)), tl.max(tl.abs(u))))
    tl.atomic_max(AMAX + 2, tl.max(tl.abs(h)))


@triton.jit
def _fp8_moe_down_dgrad_swiglu_kernel(DY, TOK, P, H8, DP, WD, GU8, DGU8, OFFS, SC, AMAX, K, I,
                                      E: tl.constexpr, BLOCK_M: tl.constexpr,
                                      BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                                      GROUP_M: tl.constexpr, PLAN):
    """Gather dy by token and reuse dy @ Wd for both the router derivative
    and the probability-scaled SwiGLU backward. Record the amax of the
    weighted dy for the down-projection weight gradient."""
    if PLAN is not None:
        found, expert, row_start, rows_e, m_tile, n_tile = _scheduled_tile(PLAN, tl.program_id(0), I, BLOCK_N)
    else:
        found, expert, row_start, rows_e, m_tile, n_tile = _expert_tile(
            OFFS, tl.program_id(0), I, E, BLOCK_M, BLOCK_N, GROUP_M)
    if not found:
        return
    lm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m = (lm < rows_e)[:, None]
    rows = row_start + lm
    token = tl.load(TOK + rows, mask=lm < rows_e, other=0).to(tl.int32)
    p = tl.load(P + rows, mask=lm < rows_e, other=0.).to(tl.float32)
    a_ptrs = DY + token[:, None] * K + rk[None, :]
    b_ptrs = WD + expert * (K * I) + rk[:, None] * I + rn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    dy_amax = 0.0
    for _ in range(0, K, BLOCK_K):
        dy = tl.load(a_ptrs, mask=m, other=0.0)
        if n_tile == 0:
            weighted = (dy.to(tl.float32) * p[:, None]).to(tl.bfloat16)
            dy_amax = tl.maximum(dy_amax, tl.max(tl.abs(weighted.to(tl.float32))))
        acc = tl.dot(dy, tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * I
    if n_tile == 0:
        tl.atomic_max(AMAX + 4, dy_amax)
    h = tl.load(H8 + rows[:, None] * I + rn[None, :], mask=m, other=0.0)
    h = h.to(tl.float32) / tl.load(SC + 2)
    tl.store(DP + rows * (I // BLOCK_N) + n_tile, tl.sum(acc * h, 1), mask=lm < rows_e)
    dh = (acc * p[:, None]).to(tl.bfloat16).to(tl.float32)
    s_gu = 1.0 / tl.load(SC + 1)
    q = tl.load(SC + 3)
    gu_ptrs = GU8 + rows[:, None] * (2 * I) + rn[None, :]
    g = tl.load(gu_ptrs, mask=m, other=0.0).to(tl.float32) * s_gu
    u = tl.load(gu_ptrs + I, mask=m, other=0.0).to(tl.float32) * s_gu
    sig = tl.sigmoid(g)
    d_gate = dh * u * (sig * (1.0 + g * (1.0 - sig)))
    d_up = dh * g * sig
    out_ptrs = DGU8 + rows[:, None] * (2 * I) + rn[None, :]
    tl.store(out_ptrs, tl.clamp(d_gate * q, -57344.0, 57344.0).to(tl.float8e5), mask=m)
    tl.store(out_ptrs + I, tl.clamp(d_up * q, -57344.0, 57344.0).to(tl.float8e5), mask=m)
    tl.atomic_max(AMAX + 3, tl.maximum(tl.max(tl.abs(d_gate)), tl.max(tl.abs(d_up))))


@triton.jit
def _routed_gate_wgrad_kernel(A, B, TOK, OFFS, ORDER, OUT, SA, SB, MA, NB,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """A is in expert order and B is in token order. Gather the rows of B
    inside the reduction. Run experts largest first to limit the tail."""
    pid = tl.program_id(0)
    expert = tl.load(ORDER + tl.program_id(1))
    num_n = tl.cdiv(NB, BLOCK_N)
    rm = (pid // num_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (pid % num_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_start = 0
    if expert > 0:
        row_start = tl.load(OFFS + expert - 1)
    row_end = tl.load(OFFS + expert)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # start on a BLOCK_K boundary (masking the previous expert's rows) so the loads
    # stay provably aligned
    for r0 in range((row_start // BLOCK_K) * BLOCK_K, row_end, BLOCK_K):
        kmask = ((r0 + rk) >= row_start) & ((r0 + rk) < row_end)
        a = tl.load(A + (r0 + rk)[None, :] * MA + rm[:, None], mask=kmask[None, :], other=0.0)
        token = tl.load(TOK + r0 + rk, mask=kmask, other=0).to(tl.int32)
        b = tl.load(B + token[:, None] * NB + rn[None, :], mask=kmask[:, None], other=0.0)
        acc = tl.dot(a, b, acc)
    if SA is not None:
        acc = acc / (tl.load(SA) * tl.load(SB))
    tl.store(OUT + expert * (MA * NB) + rm[:, None] * NB + rn[None, :], acc)


@triton.jit
def _expert_chunk(OFFS, cid, CH: tl.constexpr, E: tl.constexpr):
    """Map a chunk id onto (expert, row range) with every expert's rows cut into
    CH-row chunks (the grid is sized for cdiv(R, CH) + E chunks)."""
    expert, start, end, slot = _expert_range(OFFS, cid, E, CH)
    rs = start + slot * CH
    return (expert < E) & (rs < end), expert, rs, tl.minimum(rs + CH, end)


@triton.jit
def _fp8_moe_wgrad_rows_kernel(A, B, TOK, P, OFFS, OUT, SA, SB, MA, NB,
                               CH: tl.constexpr, E: tl.constexpr, BLOCK_R: tl.constexpr,
                               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """Accumulate a chunk of the down-projection gradient into fp32 output.
    Gather dy by token, weight and quantize it in registers. Row splitting
    limits the tail when one expert receives most of the tokens."""
    found, expert, rs, re = _expert_chunk(OFFS, tl.program_id(1), CH, E)
    if not found:
        return
    pid = tl.program_id(0)
    num_n = tl.cdiv(NB, BLOCK_N)
    rm = (pid // num_n) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (pid % num_n) * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    qa = tl.load(SA)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for r0 in range((rs // BLOCK_R) * BLOCK_R, re, BLOCK_R):  # aligned start
        rows = r0 + rr
        rmask = ((rows >= rs) & (rows < re))[:, None]
        token = tl.load(TOK + rows, mask=(rows >= rs) & (rows < re), other=0).to(tl.int32)
        p = tl.load(P + rows, mask=(rows >= rs) & (rows < re), other=0.).to(tl.float32)
        a = tl.load(A + token[:, None] * MA + rm[None, :], mask=rmask, other=0.0)
        a = (a.to(tl.float32) * p[:, None]).to(tl.bfloat16)
        a = tl.clamp(a.to(tl.float32) * qa, -57344.0, 57344.0).to(tl.float8e5)
        b = tl.load(B + rows[:, None] * NB + rn[None, :], mask=rmask, other=0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    tl.atomic_add(OUT + expert * (MA * NB) + rm[:, None] * NB + rn[None, :],
                  acc / (qa * tl.load(SB)), sem="relaxed")


FP8_MOE_WGRAD_CHUNK = 4096


def _fp8_quantize_experts(w: torch.Tensor):
    """Per-expert e4m3 copies of (E, out, in) fp32 master weights (pow2 scales)."""
    w = w.contiguous()
    amax = w.detach().abs().amax(dim=(1, 2)).clamp(min=1e-30)
    q = torch.exp2(torch.floor(torch.log2(448.0 / amax)))
    return (w.detach() * q[:, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), q


def _fp8_moe_project(x, w, offsets, scale, wscale, *, backward):
    """FP8 projection in expert order for the materialized top-k reduction."""
    rows, inner = x.shape
    experts, dim, _ = w.shape
    out = torch.empty(rows, dim, device=x.device, dtype=torch.bfloat16)
    bm = bn = 128 if backward else 64
    bk = 64 if backward else (128 if inner % 128 == 0 else (64 if inner % 64 == 0 else 32))
    _grouped_gemm_kernel[((triton.cdiv(rows, bm) + experts) * (dim // bn),)](
        x, w, offsets, out, inner, dim, *x.stride(), *w.stride(), dim, 1,
        experts, bm, bn, bk, 8, None, None, None, scale, wscale,
        num_warps=4, num_stages=4 if backward else 3)
    return out


class _FP8Experts(torch.autograd.Function):
    """Quantize each token once, then gather in the expert GEMMs. Retain
    gate/up and SwiGLU activations in e4m3, with per-expert e4m3 weight
    copies and fp32 master weights and gradients. Return the weighted bf16
    result in token order."""

    @staticmethod
    def forward(ctx, x, w_gu, w_d, token_index, inverse_permutation, offsets, top_k,
                scale, amax, weights):
        T_, D = x.shape
        E, twoI, _ = w_gu.shape
        I = twoI // 2
        R = token_index.numel()
        dev = x.device
        x8 = torch.empty(T_, D, device=dev, dtype=torch.float8_e4m3fn)
        _fp8_moe_quant_kernel[(triton.cdiv(T_ * D, 8192),)](
            x.contiguous(), x8, scale, amax, T_ * D, BLOCK=8192, num_warps=4)
        w8, q_gu = _fp8_quantize_experts(w_gu)
        wd8, q_d = _fp8_quantize_experts(w_d)
        gu8 = torch.empty(R, twoI, device=dev, dtype=torch.float8_e4m3fn)
        h8 = torch.empty(R, I, device=dev, dtype=torch.float8_e4m3fn)
        bn = 32 if I % 64 else 64
        schedule = _schedule_experts(w_d, top_k, T_)
        plan = _expert_schedule(offsets, token_index, 128, 32) if schedule else None
        _fp8_moe_swiglu_fwd_kernel[((triton.cdiv(R, 128) + E) * (I // bn),)](
            x8, token_index, w8, offsets, scale, q_gu, gu8, h8, amax, D, I,
            E=E, BLOCK_M=128, BLOCK_N=bn, BLOCK_K=64, GROUP_M=8, PLAN=plan,
            num_warps=4, num_stages=4)
        ctx.schedule = schedule
        scatter = _scatter_plan(offsets, token_index, wd8) if schedule else None
        ctx.save_for_backward(x8, w8.transpose(1, 2).contiguous(), q_gu,
                              w_d.to(torch.bfloat16).contiguous(), gu8, h8, offsets,
                              inverse_permutation, token_index, scale, amax, weights, scatter)
        ctx.top_k = top_k
        if scatter is not None:
            return _routed_sum_gemm(h8, wd8, offsets, token_index, top_k, scatter,
                                    weights, scale[2:], q_d)
        out = _fp8_moe_project(h8, wd8, offsets, scale[2:], q_d, backward=False)
        return _sum_topk_rows(out * weights[:, None], inverse_permutation, top_k).to(x.dtype)

    @staticmethod
    def backward(ctx, dout):
        (x8, w8t, q_gu, wd, gu8, h8, offsets, inverse_permutation, token_index,
         scale, amax, weights, scatter) = ctx.saved_tensors
        dout = dout.to(torch.bfloat16).contiguous()
        R, D = token_index.numel(), dout.shape[1]
        E, _, I = wd.shape
        dev = dout.device
        dgu8 = torch.empty(R, 2 * I, device=dev, dtype=torch.float8_e5m2)
        bn = 32 if I % 64 else 64
        dp = torch.empty(R, I // bn, device=dev, dtype=torch.float32)
        plan = _expert_schedule(offsets, token_index, 64, 32) if ctx.schedule else None
        _fp8_moe_down_dgrad_swiglu_kernel[((triton.cdiv(R, 64) + E) * (I // bn),)](
            dout, token_index, weights, h8, dp, wd, gu8, dgu8, offsets, scale, amax, D, I,
            E=E, BLOCK_M=64, BLOCK_N=bn, BLOCK_K=32, GROUP_M=8, PLAN=plan,
            num_warps=4, num_stages=4)
        if not _can_scatter(w8t):
            scatter = None
        if scatter is not None:
            dx = _routed_sum_gemm(dgu8, w8t, offsets, token_index, ctx.top_k, scatter,
                                  None, scale[3:], q_gu)
        else:
            dx = _fp8_moe_project(dgu8, w8t, offsets, scale[3:], q_gu, backward=True)
        counts = torch.diff(offsets, prepend=offsets.new_zeros(1))
        order = torch.argsort(counts, descending=True).to(torch.int32)  # largest expert first
        dw_gu = torch.empty(E, 2 * I, D, device=dev, dtype=torch.float32)
        _routed_gate_wgrad_kernel[((I // bn) * (D // 128), E)](
            dgu8, x8, token_index, offsets, order, dw_gu, scale[3:], scale[0:], 2 * I, D,
            BLOCK_M=2 * bn, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=3)
        dw_d = torch.zeros(E, D, I, device=dev, dtype=torch.float32)
        wd_bn = 128 if I % 128 == 0 else bn
        _fp8_moe_wgrad_rows_kernel[(D // 128 * (I // wd_bn), triton.cdiv(R, FP8_MOE_WGRAD_CHUNK) + E)](
            dout, h8, token_index, weights, offsets, dw_d, scale[4:], scale[2:], D, I, CH=FP8_MOE_WGRAD_CHUNK, E=E,
            BLOCK_R=32, BLOCK_M=128, BLOCK_N=wd_bn, num_warps=4, num_stages=3)
        dxn = dx if scatter is not None else _sum_topk_rows(dx, inverse_permutation, ctx.top_k)
        return dxn, dw_gu, dw_d, None, None, None, None, None, None, dp.sum(1).to(weights.dtype)


# --------------------------------------------------------------------------- #
# Fused SwiGLU grouped GEMM (Triton): h = silu(x W_gate^T) * (x W_up^T)
# --------------------------------------------------------------------------- #
try:  # inductor inlines user Triton kernels and expects the `triton`/`tl` names
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None


FUSED_SWIGLU = True  # --no-fused-swiglu falls back to GEMM + separate SwiGLU


def _use_fused_swiglu(x: torch.Tensor) -> bool:
    return FUSED_SWIGLU and triton is not None and x.is_cuda and x.dtype == torch.bfloat16


@triton.jit
def _swiglu_gemm_kernel(
    X, W, OFFS, TOK, GU, H, RSTD,
    K: tl.constexpr, I: tl.constexpr,
    stride_xr, stride_xk,
    stride_we, stride_wn, stride_wk,
    stride_gur, stride_gun,
    stride_hr, stride_hn,
    E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, WRITE_GU: tl.constexpr, NORM: tl.constexpr,
    GATHER: tl.constexpr, EPS: tl.constexpr, DENSE_ROWS: tl.constexpr, PLAN,
):
    """gate_up = x @ W_e^T per group, SwiGLU in the epilogue. With NORM, x is the
    raw input of an RMSNorm whose weight is folded into W: the row sum of squares
    accumulates from the x tiles the MMA reads and gate_up is scaled by rstd
    before rounding (rstd stored to RSTD by the n_tile == 0 programs)."""
    if DENSE_ROWS > 0:
        # The aligned dense case has neither ragged rows nor tile tails.
        pid = tl.program_id(0)
        num_n: tl.constexpr = I // BLOCK_N
        expert, row_start, rows_e = 0, 0, DENSE_ROWS
        m_tile, n_tile = pid // num_n, pid % num_n
    elif PLAN is not None:
        found, expert, row_start, rows_e, m_tile, n_tile = _scheduled_tile(PLAN, tl.program_id(0), I, BLOCK_N)
        if not found:
            return
    else:
        found, expert, row_start, rows_e, m_tile, n_tile = _expert_tile(
            OFFS, tl.program_id(0), I, E, BLOCK_M, BLOCK_N, GROUP_M)
        if not found:
            return
    # ---- main loop -------------------------------------------------------
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_mask = tl.full((BLOCK_M,), True, tl.int1) if DENSE_ROWS > 0 else rm < rows_e
    x_rows = row_start + rm
    if GATHER:
        x_rows = tl.load(TOK + x_rows, mask=row_mask, other=0).to(tl.int32)
    x_ptrs = X + x_rows[:, None] * stride_xr + rk[None, :] * stride_xk
    wg_ptrs = W + expert * stride_we + rn[None, :] * stride_wn + rk[:, None] * stride_wk
    wu_ptrs = W + expert * stride_we + (rn + I)[None, :] * stride_wn + rk[:, None] * stride_wk
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    n_mask = tl.full((BLOCK_N,), True, tl.int1) if DENSE_ROWS > 0 else rn < I
    for k0 in range(0, K, BLOCK_K):
        k_mask = tl.full((BLOCK_K,), True, tl.int1) if DENSE_ROWS > 0 else (k0 + rk) < K
        x = tl.load(x_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        if NORM:
            xf = x.to(tl.float32)
            ss += tl.sum(xf * xf, 1)
        wg = tl.load(wg_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        wu = tl.load(wu_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc_g = tl.dot(x, wg, acc_g)
        acc_u = tl.dot(x, wu, acc_u)
        x_ptrs += BLOCK_K * stride_xk
        wg_ptrs += BLOCK_K * stride_wk
        wu_ptrs += BLOCK_K * stride_wk
    # ---- epilogue --------------------------------------------------------
    rows = row_start + rm
    if NORM:
        r = tl.rsqrt(ss / K + EPS)
        acc_g = acc_g * r[:, None]
        acc_u = acc_u * r[:, None]
        if n_tile == 0:
            tl.store(RSTD + rows, r, mask=row_mask)
    g16 = acc_g.to(tl.bfloat16)
    u16 = acc_u.to(tl.bfloat16)
    out_mask = row_mask[:, None] & n_mask[None, :]
    if WRITE_GU:
        tl.store(GU + rows[:, None] * stride_gur + rn[None, :] * stride_gun, g16, mask=out_mask)
        tl.store(GU + rows[:, None] * stride_gur + (rn + I)[None, :] * stride_gun, u16, mask=out_mask)
    g = g16.to(tl.float32)
    u = u16.to(tl.float32)
    h = g * tl.sigmoid(g) * u
    tl.store(H + rows[:, None] * stride_hr + rn[None, :] * stride_hn, h.to(tl.bfloat16), mask=out_mask)


def _swiglu_gemm(x, w, offs, *, token_index=None, plan=None, write_gu=True, rstd=None, eps=0.0,
                 BLOCK_M=64, BLOCK_N=64, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3):
    """x (R, K) bf16 sorted by group, w (E, 2I, K) bf16, offs (E,) int32 -> (gu, h).
    With rstd (R,) fp32, x is RMSNorm'd on the fly (weight folded into w) and the
    kernel fills rstd. With token_index, gather the input tile directly
    from the token-major tensor instead of materializing its repeated rows."""
    K = x.shape[1]
    R = x.shape[0] if token_index is None else token_index.numel()
    E, twoI, _ = w.shape
    I = twoI // 2
    gu = torch.empty(R, twoI, device=x.device, dtype=x.dtype) if write_gu else None
    h = torch.empty(R, I, device=x.device, dtype=x.dtype)
    dense = (rstd is not None and E == 1 and token_index is None and R % BLOCK_M == 0
             and I % BLOCK_N == 0 and K % BLOCK_K == 0)
    max_tiles = (R // BLOCK_M * (I // BLOCK_N) if dense else
                 (triton.cdiv(R, BLOCK_M) + E) * triton.cdiv(I, BLOCK_N))
    _swiglu_gemm_kernel[(max_tiles,)](
        x, w, offs, token_index, gu if write_gu else h, h, h if rstd is None else rstd,
        K, I,
        x.stride(0), x.stride(1),
        w.stride(0), w.stride(1), w.stride(2),
        gu.stride(0) if write_gu else 0, gu.stride(1) if write_gu else 0,
        h.stride(0), h.stride(1),
        E=E, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=GROUP_M,
        WRITE_GU=write_gu, NORM=rstd is not None, GATHER=token_index is not None, EPS=eps,
        DENSE_ROWS=R if dense else 0, PLAN=plan,
        num_warps=num_warps, num_stages=num_stages,
    )
    return gu, h




@triton.jit
def _grouped_gemm_kernel(
    X, W, OFFS, OUT, K: tl.constexpr, N: tl.constexpr,
    stride_xr, stride_xk, stride_we, stride_wn, stride_wk, stride_or, stride_on,
    E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_TILES: tl.constexpr, PLAN, TOK, P, SX, SW,
):
    """Project rows with their expert weights, optionally dequantizing
    FP8 operands and accumulating the result directly in token order.
    With a plan each y-grid slice owns GROUP_TILES output column tiles.
    Otherwise GROUP_TILES is the row grouping for the ordinary GEMM.
    """
    if PLAN is not None:
        found, expert, row_start, rows_e, m_tile, n_tile = _scheduled_tile(
            PLAN, tl.program_id(0), GROUP_TILES * BLOCK_N, BLOCK_N)
        n_tile += tl.program_id(1) * GROUP_TILES
    else:
        found, expert, row_start, rows_e, m_tile, n_tile = _expert_tile(
            OFFS, tl.program_id(0), N, E, BLOCK_M, BLOCK_N, GROUP_TILES)
    if not found:
        return
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_mask = rm < rows_e
    n_mask = rn < N
    x_ptrs = X + (row_start + rm)[:, None] * stride_xr + rk[None, :] * stride_xk
    w_ptrs = W + expert * stride_we + rn[None, :] * stride_wn + rk[:, None] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_mask = (k0 + rk) < K
        x = tl.load(x_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
    rows = row_start + rm
    if SX is not None:
        acc = acc / (tl.load(SX) * tl.load(SW + expert))
    if TOK is not None:
        # Only used for full-width output tiles. Preserve the bf16
        # projection and the compiled fp32 top-k product and reduction.
        tk = tl.load(TOK + rows, mask=row_mask, other=0).to(tl.int32)
        y = acc.to(tl.bfloat16)
        if P is not None:
            p = tl.load(P + rows, mask=row_mask, other=0.0).to(tl.float32)
            y = y.to(tl.float32) * p[:, None]
        tl.atomic_add(OUT + tk[:, None] * N + rn[None, :], y.to(tl.float32),
                      mask=row_mask[:, None], sem="relaxed")
    else:
        tl.store(OUT + rows[:, None] * stride_or + rn[None, :] * stride_on, acc.to(tl.bfloat16),
                 mask=row_mask[:, None] & n_mask[None, :])


def _grouped_gemm(x, w, offs, *, transpose_w=False):
    """x (R, K) bf16 with rows sorted by group; w (E, N, K) bf16, or (E, K, N)
    with transpose_w=True (read through strides, no copy); offs (E,) int32
    cumulative row counts -> (R, N) bf16.  Device-side offsets: no host sync.
    Tile configs are the measured best for the default MoE shapes on GB10."""
    R, K = x.shape
    E = w.shape[0]
    N = w.shape[2] if transpose_w else w.shape[1]
    se, sn, sk = (w.stride(0), w.stride(2), w.stride(1)) if transpose_w else w.stride()
    if N <= 512 and K >= 1024:
        bm, bn, bk, warps = 64, 128, 64, 8
    else:
        bm, bn, bk, warps = 64, 256, 32, 4
    out = torch.empty(R, N, device=x.device, dtype=x.dtype)
    max_tiles = (triton.cdiv(R, bm) + E) * triton.cdiv(N, bn)
    _grouped_gemm_kernel[(max_tiles,)](
        x, w, offs, out, K, N, x.stride(0), x.stride(1), se, sn, sk, out.stride(0), out.stride(1),
        E=E, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_TILES=8,
        PLAN=None, TOK=None, P=None, SX=None, SW=None, num_warps=warps, num_stages=3,
    )
    return out


def _routed_sum_gemm(x, w, offs, tokens, top_k, plan, weights=None, sx=None, sw=None):
    """Scatter contributions straight into a token-major fp32 accumulator.
    With router weights compute the down projection, otherwise the input
    derivative using the transposed gate/up projection.
    """
    rows, inner = x.shape
    experts = w.shape[0]
    se, sn, sk = w.stride()
    dim = w.shape[1]
    if weights is None and sx is None:  # FP8 already stores a transposed weight
        dim = w.shape[2]
        sn, sk = sk, sn
    out = torch.zeros((rows // top_k, dim), device=x.device, dtype=torch.float32)
    bm, bn = 64, 128
    bk = 64 if inner % 64 == 0 else 32
    split = 2 if w.numel() * w.element_size() > _SCATTER_BANK_BYTES and dim % 256 == 0 else 1
    cols = dim // (bn * split)
    _grouped_gemm_kernel[(plan.shape[0] * cols, split)](
        x, w, offs, out, inner, dim, *x.stride(), se, sn, sk, dim, 1, experts, bm, bn, bk, cols,
        plan, tokens, weights, sx, sw, num_warps=4, num_stages=3)
    return out.bfloat16()


@triton.jit
def _grouped_wgrad_kernel(
    A, B, OFFS, OUT, N, K,
    stride_ar, stride_an, stride_br, stride_bk, stride_oe, stride_on, stride_ok,
    E: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """OUT[e, n, k] = sum over rows r of group e of A[r, n] * B[r, k]: the
    grouped weight gradient, reading A and B in their natural row-major
    layout (no transposed copy of the (R, N) activation gradient)."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BLOCK_N)
    num_k = tl.cdiv(K, BLOCK_K)
    expert = pid // (num_n * num_k)
    rem = pid % (num_n * num_k)
    n_tile = rem // num_k
    k_tile = rem % num_k
    row_start = 0
    if expert > 0:
        row_start = tl.load(OFFS + expert - 1)
    row_end = tl.load(OFFS + expert)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    rr = tl.arange(0, BLOCK_R)
    n_mask = rn < N
    k_mask = rk < K
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for r0 in range(row_start, row_end, BLOCK_R):
        rows = r0 + rr
        r_mask = rows < row_end
        a = tl.load(A + rows[:, None] * stride_ar + rn[None, :] * stride_an,
                    mask=r_mask[:, None] & n_mask[None, :], other=0.0)
        b = tl.load(B + rows[:, None] * stride_br + rk[None, :] * stride_bk,
                    mask=r_mask[:, None] & k_mask[None, :], other=0.0)
        acc = tl.dot(tl.trans(a), b, acc)
    tl.store(OUT + expert * stride_oe + rn[:, None] * stride_on + rk[None, :] * stride_ok,
             acc.to(tl.bfloat16), mask=n_mask[:, None] & k_mask[None, :])


def _grouped_wgrad(grad_out, x, offs):
    """grad_out (R, N), x (R, K) bf16 with rows sorted by group -> (E, N, K) bf16."""
    R, N = grad_out.shape
    K = x.shape[1]
    E = offs.numel()
    out = torch.empty(E, N, K, device=x.device, dtype=x.dtype)
    bn = bk = 128
    grid = (E * triton.cdiv(N, bn) * triton.cdiv(K, bk),)
    _grouped_wgrad_kernel[grid](
        grad_out, x, offs, out, N, K, grad_out.stride(0), grad_out.stride(1),
        x.stride(0), x.stride(1), out.stride(0), out.stride(1), out.stride(2),
        E=E, BLOCK_R=64, BLOCK_N=bn, BLOCK_K=bk, num_warps=4, num_stages=3,
    )
    return out


class _GroupedLinear(torch.autograd.Function):
    """Expert down projection: out[r] = h[r] @ W_e^T, W (E, N, K), rows sorted by
    group.  Forward and dgrad use the Triton grouped GEMM above (faster than
    the sm_121 aten fallback and free of its host sync); the weight gradient
    uses the grouped wgrad kernel, which reads the activation gradient in its
    natural layout instead of forcing a transposed copy of it."""

    @staticmethod
    def forward(ctx, h, weight, offs):
        ctx.save_for_backward(h, weight, offs)
        return _grouped_gemm(h, weight, offs)

    @staticmethod
    def backward(ctx, dout):
        h, weight, offs = ctx.saved_tensors
        dh = _grouped_gemm(dout, weight, offs, transpose_w=True)
        dw = _grouped_wgrad(dout, h, offs)
        return dh, dw, None


@triton.jit
def _swiglu_tiles(g, u, dh):
    sig = tl.sigmoid(g)
    d_gate = dh * u * (sig * (1.0 + g * (1.0 - sig)))
    d_up = dh * g * sig
    return d_gate.to(tl.bfloat16), d_up.to(tl.bfloat16)


@triton.jit
def _swiglu_dgrad_kernel(
    GU, DH, W, OFFS, OUT, RS, I, N,
    stride_gur, stride_dhr, stride_we, stride_wk, stride_wn, stride_or,
    E: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, SCALE_ROWS: tl.constexpr,
):
    """OUT[r, n] = sum_k d_gu[r, k] * W[e, k, n], d_gu computed from GU/DH tiles
    (with SCALE_ROWS, from DH[r] * RS[r]: d_gu is linear in dh)."""
    found, expert, row_start, rows_e, m_tile, n_tile = _expert_tile(
        OFFS, tl.program_id(0), N, E, BLOCK_M, BLOCK_N, GROUP_M)
    if not found:
        return
    rm = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    row_mask = rm < rows_e
    n_mask = rn < N
    rows = row_start + rm
    if SCALE_ROWS:
        rs = tl.load(RS + rows, mask=row_mask, other=0.0)[:, None]
    g_ptrs = GU + rows[:, None] * stride_gur + rk[None, :]
    u_ptrs = g_ptrs + I
    dh_ptrs = DH + rows[:, None] * stride_dhr + rk[None, :]
    wg_ptrs = W + expert * stride_we + rk[:, None] * stride_wk + rn[None, :] * stride_wn
    wu_ptrs = wg_ptrs + I * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, I, BLOCK_K):
        k_mask = (k0 + rk) < I
        m = row_mask[:, None] & k_mask[None, :]
        g = tl.load(g_ptrs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptrs, mask=m, other=0.0).to(tl.float32)
        dh = tl.load(dh_ptrs, mask=m, other=0.0).to(tl.float32)
        if SCALE_ROWS:
            dh = dh * rs
        d_gate, d_up = _swiglu_tiles(g, u, dh)
        wm = k_mask[:, None] & n_mask[None, :]
        wg = tl.load(wg_ptrs, mask=wm, other=0.0)
        wu = tl.load(wu_ptrs, mask=wm, other=0.0)
        acc = tl.dot(d_gate, wg, acc)
        acc = tl.dot(d_up, wu, acc)
        g_ptrs += BLOCK_K
        u_ptrs += BLOCK_K
        dh_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K * stride_wk
        wu_ptrs += BLOCK_K * stride_wk
    tl.store(OUT + rows[:, None] * stride_or + rn[None, :], acc.to(tl.bfloat16),
             mask=row_mask[:, None] & n_mask[None, :])


@triton.jit
def _swiglu_wgrad_kernel(
    GU, DH, X, TOK, OFFS, ORDER, OUT, RS, I, K,
    stride_gur, stride_dhr, stride_xr, stride_oe, stride_on, stride_ok,
    E: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GATHER: tl.constexpr, SCALE_ROWS: tl.constexpr,
):
    """OUT[e, n, k] and OUT[e, I + n, k] = sum_r d_gate[r, n] x[r, k], d_up[r, n] x[r, k]."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(I, BLOCK_N)
    num_k = tl.cdiv(K, BLOCK_K)
    expert = pid // (num_n * num_k)
    if GATHER:
        expert = tl.load(ORDER + expert)
    rem = pid % (num_n * num_k)
    n_tile = rem // num_k
    k_tile = rem % num_k
    row_start = 0
    if expert > 0:
        row_start = tl.load(OFFS + expert - 1)
    row_end = tl.load(OFFS + expert)
    rn = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    rr = tl.arange(0, BLOCK_R)
    n_mask = rn < I
    k_mask = rk < K
    acc_g = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for r0 in range(row_start, row_end, BLOCK_R):
        rows = r0 + rr
        r_mask = rows < row_end
        m = r_mask[:, None] & n_mask[None, :]
        g_off = rows[:, None] * stride_gur + rn[None, :]
        g = tl.load(GU + g_off, mask=m, other=0.0).to(tl.float32)
        u = tl.load(GU + g_off + I, mask=m, other=0.0).to(tl.float32)
        dh = tl.load(DH + rows[:, None] * stride_dhr + rn[None, :], mask=m, other=0.0).to(tl.float32)
        if SCALE_ROWS:
            dh = dh * tl.load(RS + rows, mask=r_mask, other=0.0)[:, None]
        d_gate, d_up = _swiglu_tiles(g, u, dh)
        x_rows = rows
        if GATHER:
            x_rows = tl.load(TOK + rows, mask=r_mask, other=0).to(tl.int32)
        x = tl.load(X + x_rows[:, None] * stride_xr + rk[None, :],
                    mask=r_mask[:, None] & k_mask[None, :], other=0.0)
        acc_g = tl.dot(tl.trans(d_gate), x, acc_g)
        acc_u = tl.dot(tl.trans(d_up), x, acc_u)
    out_mask = n_mask[:, None] & k_mask[None, :]
    base = OUT + expert * stride_oe + rn[:, None] * stride_on + rk[None, :] * stride_ok
    tl.store(base, acc_g.to(tl.bfloat16), mask=out_mask)
    tl.store(base + I * stride_on, acc_u.to(tl.bfloat16), mask=out_mask)


def _swiglu_dgrad(gu, dh, w, offs, *, row_scale=None, BLOCK_M=128, BLOCK_N=128, BLOCK_K=32,
                  num_warps=8, num_stages=3):
    # 128x128 tiles halve the per-tile SwiGLU-derivative recompute along N:
    # 1.08x dense / 1.19x MoE over 64x64 on GB10, bit-identical output.
    R, twoI = gu.shape
    I = twoI // 2
    E, _, N = w.shape
    out = torch.empty(R, N, device=gu.device, dtype=gu.dtype)
    grid = ((triton.cdiv(R, BLOCK_M) + E) * triton.cdiv(N, BLOCK_N),)
    _swiglu_dgrad_kernel[grid](gu, dh, w, offs, out, gu if row_scale is None else row_scale, I, N,
                               gu.stride(0), dh.stride(0),
                               w.stride(0), w.stride(1), w.stride(2), out.stride(0),
                               E=E, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K, GROUP_M=8,
                               SCALE_ROWS=row_scale is not None,
                               num_warps=num_warps, num_stages=num_stages)
    return out


def _swiglu_wgrad(gu, dh, x, offs, *, token_index=None, order=None, row_scale=None,
                  BLOCK_R=64, BLOCK_N=64, BLOCK_K=256, num_warps=8, num_stages=2):
    # K=256 tiles halve the derivative recompute along K: 1.07x dense /
    # 1.06x MoE over (32, 64, 128) on GB10, bit-identical output.
    R, twoI = gu.shape
    I = twoI // 2
    K = x.shape[1]
    E = offs.numel()
    out = torch.empty(E, twoI, K, device=gu.device, dtype=gu.dtype)
    grid = (E * triton.cdiv(I, BLOCK_N) * triton.cdiv(K, BLOCK_K),)
    _swiglu_wgrad_kernel[grid](
        gu, dh, x, token_index, offs, order, out, gu if row_scale is None else row_scale, I, K,
        gu.stride(0), dh.stride(0), x.stride(0), *out.stride(),
        E=E, BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GATHER=token_index is not None, SCALE_ROWS=row_scale is not None,
        num_warps=num_warps, num_stages=num_stages)
    return out


class _FusedSwiGLU(torch.autograd.Function):
    """One Triton kernel computes gate_up = x @ W_e^T per group and its SwiGLU
    in the epilogue, writing gate_up (for the backward) and h.  Saves the
    separate bandwidth-bound SwiGLU pass over the (R, 2I) activation that the
    plain GEMM-then-pointwise formulation needs; the backward is the usual
    SwiGLU derivative (fused by inductor) plus the dgrad/wgrad GEMMs.
    Rounding points match the unfused path: gate_up rounded to bf16, SwiGLU
    evaluated in fp32 from the rounded values."""

    @staticmethod
    def forward(ctx, x, weight, offs):
        gu, h = _swiglu_gemm(x, weight, offs)
        ctx.save_for_backward(x, weight, gu, offs)
        return h

    @staticmethod
    def backward(ctx, dh):
        x, weight, gu, offs = ctx.saved_tensors
        dh = dh.contiguous()
        # SwiGLU derivative computed inside both GEMM prologues: no d_gate_up
        # buffer is ever written or re-read (7.6 -> 6.0 ms per dense layer).
        dx = _swiglu_dgrad(gu, dh, weight, offs)
        dw = _swiglu_wgrad(gu, dh, x, offs)
        return dx, dw, None


FUSED_NORM_MLP = True  # --no-fused-norm-mlp: separate post-attention RMSNorm + _FusedSwiGLU


def _use_fused_norm_mlp(block, h: torch.Tensor) -> bool:
    return (FUSED_NORM_MLP and not block.is_sparse and _use_fused_swiglu(h)
            and h.dim() == 2)


SWIGLU_FUSED_BWD_MAX_D = 512


@triton.jit
def _swiglu_bwd_mat_kernel(GU, DH, RS, DGU, R, I, BLOCK_R: tl.constexpr, BLOCK_I: tl.constexpr):
    """Materialize rstd * d_gu (bf16) once for wide models (D > 512) where
    recomputing the SwiGLU derivative inside every dgrad/wgrad tile loses to
    one bandwidth-bound pass + cuBLAS GEMMs (saves ~92-115 ms/step on 0.6B)."""
    pr = tl.program_id(0)
    pi = tl.program_id(1)
    rr = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    ri = pi * BLOCK_I + tl.arange(0, BLOCK_I)
    m = (rr < R)[:, None] & (ri < I)[None, :]
    g = tl.load(GU + rr[:, None] * (2 * I) + ri[None, :], mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + rr[:, None] * (2 * I) + (ri + I)[None, :], mask=m, other=0.0).to(tl.float32)
    d = tl.load(DH + rr[:, None] * I + ri[None, :], mask=m, other=0.0).to(tl.float32)
    d = d * tl.load(RS + rr, mask=rr < R, other=0.0)[:, None]
    dg, du = _swiglu_tiles(g, u, d)
    tl.store(DGU + rr[:, None] * (2 * I) + ri[None, :], dg, mask=m)
    tl.store(DGU + rr[:, None] * (2 * I) + (ri + I)[None, :], du, mask=m)


@triton.jit
def _down_dgrad_swiglu_kernel(DY, WD, GU, H, WGT, RSTD, DGU, D: tl.constexpr, I: tl.constexpr,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                              BLOCK_K: tl.constexpr):
    """dout = dy @ W_down followed by d_gu = SwiGLU'(gu, rstd * dout).
    Only d_gu goes to memory. The bf16 cast on dout matches a separate GEMM.
    For small D the two gate/up products cost less than storing GU in
    forward and loading it here. Redo them using the same folded weight,
    K order, rstd and bf16 rounding. All matrices are contiguous and the
    caller checks that the tiles divide the dimensions."""
    pid = tl.program_id(0)
    m = pid // (I // BLOCK_N) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = pid % (I // BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    if GU is None:
        g_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        u_acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k0 in range(0, D, BLOCK_K):
        rows = m[:, None] * D + k0 + k[None, :]
        dy = tl.load(DY + rows)
        wd = tl.load(WD + (k0 + k[:, None]) * I + n[None, :])
        if GU is None:
            x = tl.load(H + rows)
            w = WGT + (k0 + k[:, None]) * (2 * I) + n[None, :]
            g_acc = tl.dot(x, tl.load(w), g_acc)
            u_acc = tl.dot(x, tl.load(w + I), u_acc)
        acc = tl.dot(dy, wd, acc)
    off = m[:, None] * (2 * I) + n[None, :]
    r = tl.load(RSTD + m)
    if GU is None:
        g = (g_acc * r[:, None]).to(tl.bfloat16).to(tl.float32)
        u = (u_acc * r[:, None]).to(tl.bfloat16).to(tl.float32)
    else:
        g = tl.load(GU + off).to(tl.float32)
        u = tl.load(GU + off + I).to(tl.float32)
    dout = acc.to(tl.bfloat16).to(tl.float32) * r[:, None]
    dg, du = _swiglu_tiles(g, u, dout)
    tl.store(DGU + off, dg)
    tl.store(DGU + off + I, du)


def _norm_swiglu_fwd(h, norm_w, w_gu, eps, *, write_gu=True):
    wp = (w_gu * norm_w).to(torch.bfloat16).unsqueeze(0)
    offs = torch.full((1,), h.shape[0], device=h.device, dtype=torch.int32)
    rstd = torch.empty(h.shape[0], device=h.device, dtype=torch.float32)
    cfg = dict(BLOCK_M=128, num_stages=4) if h.shape[1] >= 1024 else {}
    if h.shape[1] == 512 and not write_gu and h.shape[0] % 128 == 0:
        cfg = dict(BLOCK_M=128, GROUP_M=1, num_stages=4)
    gu, out = _swiglu_gemm(h, wp, offs, write_gu=write_gu, rstd=rstd, eps=eps, **cfg)
    return out, gu, wp, offs, rstd


class _NormSwiGLU(torch.autograd.Function):
    """Dense SwiGLU with the RMSNorm gain folded into the gate/up weights.
    With w_down include the down projection and residual, so its dgrad
    produces both SwiGLU gradients directly and the input gradient can
    include the residual in the norm backward epilogue."""
    @staticmethod
    def forward(ctx, h, norm_w, w_gu, eps, w_down=None):
        recompute = w_down is not None and h.shape[1] <= 512 and h.is_contiguous()
        out, gu, wp, offs, rstd = _norm_swiglu_fwd(
            h, norm_w, w_gu, eps, write_gu=not recompute)
        if w_down is not None:
            wd = w_down.to(torch.bfloat16)
            ctx.save_for_backward(h, norm_w, w_gu, wp, gu, offs, rstd, wd.contiguous(), out)
            return h + out @ wd.t()
        ctx.save_for_backward(h, norm_w, w_gu, wp, gu, offs, rstd)
        return out

    @staticmethod
    def backward(ctx, dout):
        h, norm_w, w_gu, wp, gu, offs, rstd, *down = ctx.saved_tensors
        dout = dout.contiguous()
        rows, dim = h.shape
        inter = wp.shape[1] // 2
        if down:
            wd, out = down
            dwd = dout.t() @ out
            dgu = torch.empty((rows, 2 * inter), device=h.device, dtype=h.dtype)
            if gu is None:
                bn, bk, warps, stages = 64, 32, 4, 3
                wgt = wp[0].t().contiguous()
            else:
                bn, bk = (64 if dim >= 1536 else 128), 64
                warps, stages = (4 if dim >= 768 else 8), (4 if bn == 64 else 3)
                wgt = None
            _down_dgrad_swiglu_kernel[(rows // 64 * (inter // bn),)](
                dout, wd, gu, h, wgt, rstd, dgu, dim, inter,
                BLOCK_M=64, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)
        elif dim > SWIGLU_FUSED_BWD_MAX_D:
            dgu = torch.empty_like(gu)
            _swiglu_bwd_mat_kernel[(triton.cdiv(rows, 16), triton.cdiv(inter, 128))](
                gu, dout, rstd, dgu, rows, inter, BLOCK_R=16, BLOCK_I=128, num_warps=4)
        else:
            dgu = None

        # Both paths scale each row of d_gu by rstd, so the input and
        # weight gradients use unnormalized h and the folded weights.
        if down and dim == 512 and h.is_contiguous():
            dh = _norm_dgrad(dgu, wp[0], h, rstd, dout, round_p=True)
            dwp = (dgu.t() @ h).float()
        else:
            if dgu is not None:
                p = (dgu @ wp[0]).float()
                dwp = (dgu.t() @ h).float()
            else:
                p = _swiglu_dgrad(gu, dout, wp, offs, row_scale=rstd).float()
                dwp = _swiglu_wgrad(gu, dout, h, offs, row_scale=rstd)[0].float()
            hf = h.float()
            coef = rstd * rstd * (hf * p).sum(-1) / dim
            dh = (p - coef[:, None] * hf).to(h.dtype)
            if down:
                dh = dh + dout
        grads = (dh, (dwp * w_gu).sum(0), dwp * norm_w, None)
        return (*grads, dwd.float()) if down else grads


class TopKRouter(nn.Module):
    """Qwen3-MoE router: bias-free logits, fp32 softmax, then top-k."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size))

    def forward(self, hidden_states: torch.Tensor):
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        routing_weights, selected_experts = torch.topk(
            router_probs, self.top_k, dim=-1
        )
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(
                dim=-1, keepdim=True
            )
        return (
            router_logits,
            routing_weights.to(dtype=router_logits.dtype),
            selected_experts,
        )


def _grouped_linear(
    hidden_states: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Jagged grouped linear for expert weights shaped (E, out, in).

    Torch's CUDA grouped GEMM is the production path.  The small eager
    fallback keeps CPU unit tests and older Torch builds functional.
    """
    grouped_mm = getattr(F, "grouped_mm", None)
    if hidden_states.is_cuda and grouped_mm is not None:
        # grouped_mm is not autocast-aware. SparkGPT retains fp32 master
        # parameters, so explicitly form the same bf16 compute view that
        # autocast supplies to ordinary dense linear layers.
        compute_weights = weights.to(dtype=hidden_states.dtype)
        return grouped_mm(
            hidden_states,
            compute_weights.transpose(-2, -1),
            offs=offsets,
        )

    outputs = []
    start = 0
    for expert_idx, end_tensor in enumerate(offsets):
        end = int(end_tensor.item())
        if end > start:
            outputs.append(F.linear(hidden_states[start:end], weights[expert_idx]))
        start = end
    if not outputs:
        return hidden_states.new_empty((0, weights.shape[1]))
    return torch.cat(outputs, dim=0)


class _GatherTopK(torch.autograd.Function):
    """rows = hidden[token_index] where every token appears exactly top_k
    times.  The backward is therefore a plain gather + sum over the top_k slots
    (deterministic, coalesced) instead of autograd's default sort-based
    index_put_(accumulate=True)."""

    @staticmethod
    def forward(ctx, hidden, token_index, inverse_permutation, top_k):
        ctx.save_for_backward(inverse_permutation)
        ctx.top_k = top_k
        return hidden[token_index]

    @staticmethod
    def backward(ctx, grad_rows):
        (inverse_permutation,) = ctx.saved_tensors
        return _sum_topk_rows(grad_rows, inverse_permutation, ctx.top_k), None, None, None


def _sum_topk_rows(rows, inverse_permutation, top_k):
    """out[t] = sum over the top_k slots of rows[inverse_permutation[t, s]].
    (Measured: this gather -> view -> sum form compiles ~1.5% faster end to
    end than top_k explicit per-slot gathers added pointwise.)"""
    return rows[inverse_permutation].view(-1, top_k, rows.shape[-1]).sum(dim=1)


class _CombineTopK(torch.autograd.Function):
    """out[t] = sum_s w[j(t,s)] * rows[j(t,s)] for the top_k sorted rows j of
    token t, using only gathers in both directions: the forward gathers the
    weighted rows back into assignment order and sums the top_k slots; the
    backward gathers grad_out by token index.  Autograd's default for the
    same scatter would be an index_put into a zero-filled buffer forward and a
    sort-based accumulation backward."""

    @staticmethod
    def forward(ctx, rows, weights, inverse_permutation, token_index, top_k):
        ctx.save_for_backward(rows, weights, token_index)
        ctx.top_k = top_k
        weighted = rows * weights.unsqueeze(-1)
        return _sum_topk_rows(weighted, inverse_permutation, top_k)

    @staticmethod
    def backward(ctx, grad_out):
        rows, weights, token_index = ctx.saved_tensors
        grad_rows_full = grad_out[token_index]
        grad_rows = grad_rows_full * weights.unsqueeze(-1)
        grad_weights = (grad_rows_full * rows).sum(dim=-1)
        return grad_rows, grad_weights, None, None, None


@triton.jit
def _routed_dgrad_kernel(DY, W, H, X, WGU, OFFS, TOK, P, DH, DP,
                         E: tl.constexpr, D: tl.constexpr, I: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PLAN):
    """Form the unweighted hidden derivative first. For a routed row
    y = p * (h @ W.T), dp = dot(dy, h @ W.T) = dot(dy @ W, h).
    Reduce across features in fp32 before applying p to dh and rounding.
    With WGU, also recompute the two preactivations and write d_gate_up
    directly. This removes the full gate/up buffer from each layer and
    avoids reading the saved hidden state to form dp."""
    if PLAN is not None:
        found, expert, start, count, m, n = _scheduled_tile(PLAN, tl.program_id(0), I, BN)
    else:
        found, expert, start, count, m, n = _expert_tile(OFFS, tl.program_id(0), I, E, BM, BN, 8)
    if not found:
        return
    rid = m * BM + tl.arange(0, BM)
    row = rid + start
    col = n * BN + tl.arange(0, BN)
    mask = rid < count
    token = tl.load(TOK + row, mask=mask, other=0).to(tl.int32)
    k = tl.arange(0, BK)
    p = tl.load(P + row, mask=mask, other=0.0)
    a = tl.zeros((BM, BN), dtype=tl.float32)
    if WGU is not None:
        gate = tl.zeros((BM, BN), dtype=tl.float32)
        up = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, D, BK):
        offset = token[:, None] * D + (k + k0)[None, :]
        dy = tl.load(DY + offset, mask=mask[:, None], other=0.0)
        w = tl.load(W + expert * D * I + (k + k0)[:, None] * I + col[None, :])
        if WGU is not None:
            x = tl.load(X + offset, mask=mask[:, None], other=0.0)
            ptr = WGU + expert * D * (2 * I) + col[None, :] * D + (k + k0)[:, None]
            gate = tl.dot(x, tl.load(ptr), gate)
            up = tl.dot(x, tl.load(ptr + I * D), up)
        a = tl.dot(dy.to(tl.bfloat16), w, a)
    if WGU is not None:
        g = gate.to(tl.bfloat16).to(tl.float32)
        u = up.to(tl.bfloat16).to(tl.float32)
        h = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    else:
        h = tl.load(H + row[:, None] * I + col[None, :], mask=mask[:, None], other=0.0)
    dp = tl.sum(a * h.to(tl.float32), 1)
    tl.store(DP + row * (I // BN) + n, dp, mask=mask)
    dh = (a * p[:, None]).to(tl.bfloat16)
    if WGU is not None:
        dg, du = _swiglu_tiles(g, u, dh.to(tl.float32))
        out = DH + row[:, None] * (2 * I) + col[None, :]
        tl.store(out, dg, mask=mask[:, None])
        tl.store(out + I, du, mask=mask[:, None])
    else:
        tl.store(DH + row[:, None] * I + col[None, :], dh, mask=mask[:, None])


@triton.jit
def _routed_wgrad_kernel(DY, H, OFFS, TOK, P, ORDER, DW,
                         D: tl.constexpr, I: tl.constexpr, BM: tl.constexpr,
                         BN: tl.constexpr, BK: tl.constexpr):
    """dW[e] = (p * dy[token]).T @ h for the expert's assigned rows.
    Gather and scale within the reduction, rounding at the same point
    as the materialized bf16 product."""
    pid = tl.program_id(0)
    e = pid // ((D // BM) * (I // BN))
    e = tl.load(ORDER + e)
    m = (pid // (I // BN)) % (D // BM) * BM + tl.arange(0, BM)
    n = pid % (I // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    start = tl.load(OFFS + e - 1, mask=e > 0, other=0)
    end = tl.load(OFFS + e)
    a = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(start, end, BK):
        row = i + k
        mask = row < end
        token = tl.load(TOK + row, mask=mask, other=0).to(tl.int32)
        p = tl.load(P + row, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + token[:, None] * D + m[None, :], mask=mask[:, None], other=0.0)
        h = tl.load(H + row[:, None] * I + n[None, :], mask=mask[:, None], other=0.0)
        g = (p[:, None] * dy.to(tl.float32)).to(tl.bfloat16)
        a = tl.dot(tl.trans(g), h, a)
    tl.store(DW + e * D * I + m[:, None] * I + n[None, :], a)


class _RoutedExperts(torch.autograd.Function):
    """Keep inputs and upstream gradients in token order. Reuse nearby
    token rows across experts on high fanout, and skip materializing
    expanded output matrices when direct accumulation is profitable."""

    @staticmethod
    def forward(ctx, x, gate_up, down, offsets, weights, inverse, tokens, top_k, counts,
                save_activations):
        width = 32 if down.shape[2] % 64 else 64
        # For narrow models, recomputing from the gathered input inside
        # the down backward saves more traffic than it costs in extra MMAs.
        recompute = x.shape[1] <= 512 and x.shape[1] % 128 == 0 and gate_up.is_contiguous()
        schedule = recompute and _schedule_experts(down, top_k, x.shape[0])
        plan = _expert_schedule(offsets, tokens, 64, 32 if width == 32 else 16) if schedule else None
        gu, h = _swiglu_gemm(x, gate_up, offsets, token_index=tokens, BLOCK_N=width,
                             plan=plan, write_gu=save_activations and not recompute)
        if save_activations:
            scatter = _scatter_plan(offsets, tokens, down) if schedule else None
            ctx.save_for_backward(x, gate_up, down, gu, h, offsets, weights, inverse,
                                  tokens, counts, plan, scatter)
            ctx.top_k = top_k
            if scatter is not None:
                return _routed_sum_gemm(h, down, offsets, tokens, top_k, scatter, weights)
        y = _grouped_gemm(h, down, offsets)
        return _sum_topk_rows(y * weights.unsqueeze(-1), inverse, top_k).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        (x, gate_up, down, gu, h, offsets, weights, inverse,
         tokens, counts, plan, scatter) = ctx.saved_tensors
        dy = dy.contiguous()
        E, D, I = down.shape
        R = h.shape[0]
        # Run the longest reductions first to avoid a long tail with a hot expert.
        order = torch.argsort(counts, descending=True).to(torch.int32)
        bn = 128 if I % 128 == 0 else (64 if I % 64 == 0 else 32)
        recompute = gu is None
        if recompute:
            bm, bcol, bk = (128, 32, 64) if bn == 32 else (64, 64, 32)
        else:
            bm, bcol, bk = 64, bn, 64
        grad = torch.empty((R, 2 * I if recompute else I), device=h.device, dtype=h.dtype)
        dp = torch.empty((R, I // bcol), device=h.device, dtype=torch.float32)
        if plan is not None and bm != 64:
            plan = _expert_schedule(offsets, tokens, bm, 32)
        _routed_dgrad_kernel[((triton.cdiv(R, bm) + E) * (I // bcol),)](
            dy, down, h, x, gate_up if recompute else None, offsets, tokens, weights,
            grad, dp, E, D, I, bm, bcol, bk, plan, num_warps=4, num_stages=3)
        ddown = torch.empty_like(down)
        bm = 256 if I % 128 and D % 256 == 0 else (128 if D % 128 == 0 else 64)
        bk = 64 if bn == 128 else 32
        _routed_wgrad_kernel[(E * (D // bm) * (I // bn),)](
            dy, h, offsets, tokens, weights, order, ddown, D, I, bm, bn, bk,
            num_warps=4, num_stages=3)
        if recompute:
            if not _can_scatter(gate_up):
                scatter = None
            if scatter is not None:
                dx = _routed_sum_gemm(grad, gate_up, offsets, tokens, ctx.top_k, scatter)
            else:
                dx = _grouped_gemm(grad, gate_up, offsets, transpose_w=True)
            dgate_up = torch.empty_like(gate_up)
            _routed_gate_wgrad_kernel[((I // bcol) * (D // 128), E)](
                grad, x, tokens, offsets, order, dgate_up, None, None, 2 * I, D,
                BLOCK_M=2 * bcol, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=3)
        else:
            dx = _swiglu_dgrad(gu, grad, gate_up, offsets)
            dgate_up = _swiglu_wgrad(gu, grad, x, offsets, token_index=tokens, order=order,
                                     BLOCK_N=min(64, bn))
        if scatter is None:
            dx = _sum_topk_rows(dx, inverse, ctx.top_k)
        return (dx, dgate_up, ddown, None,
                dp.sum(1).to(weights.dtype), None, None, None, None, None)


class Experts(nn.Module):
    """Packed Qwen3-MoE experts in the stock HF checkpoint layout."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(
            self.num_experts, 2 * self.intermediate_dim, self.hidden_dim
        ))
        self.down_proj = nn.Parameter(torch.empty(
            self.num_experts, self.hidden_dim, self.intermediate_dim
        ))
        # fp8 expert state (see _FP8Experts); per-rank, not checkpointed
        self.register_buffer("fp8_scale", torch.ones(5), persistent=False)
        self.register_buffer("fp8_amax", torch.zeros(5), persistent=False)
        self.register_buffer("fp8_seeded", torch.zeros(5, dtype=torch.bool), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        top_k = selected_experts.shape[-1]

        flat_experts = selected_experts.reshape(-1)
        flat_weights = routing_weights.reshape(-1)
        if hidden_states.is_cuda and top_k >= 8:
            # Keep token order within each expert for the L2 schedule.
            # Narrow sort keys also halve the number of radix passes.
            flat_experts = flat_experts.int()
            sorted_experts, permutation = torch.sort(flat_experts, stable=True)
            sorted_token_indices = (permutation // top_k).int()
        else:
            sorted_experts, permutation = torch.sort(flat_experts)
            sorted_token_indices = permutation // top_k
        inverse_permutation = torch.empty_like(permutation)
        inverse_permutation[permutation] = torch.arange(
            permutation.numel(), device=permutation.device
        )
        sorted_weights = flat_weights[permutation]
        histc_input = (
            sorted_experts.int() if hidden_states.is_cuda
            else sorted_experts.float()
        )
        tokens_per_expert = torch.histc(
            histc_input,
            bins=self.num_experts,
            min=0,
            max=self.num_experts - 1,
        )
        offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

        if _use_fp8_moe(self, hidden_states):
            return _FP8Experts.apply(
                hidden_states, self.gate_up_proj, self.down_proj, sorted_token_indices,
                inverse_permutation, offsets, top_k, self.fp8_scale, self.fp8_amax, sorted_weights,
            )
        if (_use_fused_swiglu(hidden_states) and top_k >= 2
                and self.hidden_dim % 64 == 0 and self.intermediate_dim % 32 == 0
                and sorted_weights.dtype == hidden_states.dtype):
            gate_up, down = self.gate_up_proj, self.down_proj
            if self.training and torch.is_grad_enabled() and hasattr(self, "_bf16_views"):
                gate_up, down = self._bf16_views
            return _RoutedExperts.apply(
                hidden_states.contiguous(), gate_up.to(hidden_states.dtype),
                down.to(hidden_states.dtype).contiguous(), offsets, sorted_weights,
                inverse_permutation, sorted_token_indices, top_k, tokens_per_expert,
                torch.is_grad_enabled(),
            )
        sorted_hidden = _GatherTopK.apply(
            hidden_states, sorted_token_indices, inverse_permutation, top_k
        )
        if _use_fused_swiglu(sorted_hidden):
            expert_hidden = _FusedSwiGLU.apply(
                sorted_hidden, self.gate_up_proj.to(dtype=sorted_hidden.dtype), offsets
            )
            expert_output = _GroupedLinear.apply(
                expert_hidden, self.down_proj.to(dtype=sorted_hidden.dtype), offsets
            )
        else:
            gate, up = _grouped_linear(
                sorted_hidden, self.gate_up_proj, offsets
            ).chunk(2, dim=-1)
            expert_hidden = F.silu(gate) * up
            expert_output = _grouped_linear(
                expert_hidden, self.down_proj, offsets
            )
        return _CombineTopK.apply(
            expert_output, sorted_weights, inverse_permutation,
            sorted_token_indices, top_k,
        ).to(dtype=hidden_states.dtype)


class SparseMoE(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate = TopKRouter(config)
        self.experts = Experts(config)

    def forward(self, hidden_states: torch.Tensor):
        router_logits, routing_weights, selected_experts = self.gate(hidden_states)
        output = self.experts(hidden_states, selected_experts, routing_weights)
        return output, router_logits, selected_experts


class Block(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(config)
        self.is_sparse = config.num_experts > 0 and (
            layer_idx not in config.mlp_only_layers
            and (layer_idx + 1) % config.decoder_sparse_step == 0
        )
        self.mlp = (
            SparseMoE(config)
            if self.is_sparse
            else MLP(config.hidden_size, config.intermediate_size)
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x, rope, cu_seqlens, max_seqlen, attn_tiles=None):
        if _use_fused_norm_qkv(self.self_attn, x):
            h = self.self_attn.forward_with_norm(x, self.input_layernorm, rope, cu_seqlens,
                                                 max_seqlen, attn_tiles=attn_tiles)
        else:
            h = x + self.self_attn(self.input_layernorm(x), rope, cu_seqlens, max_seqlen,
                                   attn_tiles=attn_tiles)
        if _use_fp8_mlp(self, h):
            y = _FP8MLPBlock.apply(
                h, self.post_attention_layernorm.weight, self.mlp.gate_up_proj.weight,
                self.mlp.down_proj.weight, self.mlp.fp8_scale, self.mlp.fp8_amax,
                self.post_attention_layernorm.eps,
            )
            return y, None, None
        if _use_fused_norm_mlp(self, h):
            norm = self.post_attention_layernorm
            if not torch.is_grad_enabled():
                # Skip the 2I gate/up stores when no backward pass follows.
                out = _norm_swiglu_fwd(h, norm.weight, self.mlp.gate_up_proj.weight,
                                        norm.eps, write_gu=False)[0]
                return h + self.mlp.down_proj(out), None, None
            if (h.shape[0] % 64 == 0 and 256 <= h.shape[1] <= 2048 and h.shape[1] % 64 == 0
                    and self.mlp.down_proj.weight.shape[1] % 128 == 0):
                y = _NormSwiGLU.apply(h, norm.weight, self.mlp.gate_up_proj.weight,
                                       norm.eps, self.mlp.down_proj.weight)
                return y, None, None
            out = _NormSwiGLU.apply(h, norm.weight, self.mlp.gate_up_proj.weight, norm.eps)
            return h + self.mlp.down_proj(out), None, None
        mlp_input = self.post_attention_layernorm(h)
        if self.is_sparse:
            mlp_output, router_logits, selected_experts = self.mlp(mlp_input)
            return h + mlp_output, router_logits, selected_experts
        return h + self.mlp(mlp_input), None, None


# --------------------------------------------------------------------------- #
# Fused LM head + cross-entropy (Triton), chunked over tokens
# --------------------------------------------------------------------------- #
FUSED_CE = True  # --no-fused-ce: logits = lm_head(h), then F.cross_entropy on fp32 logits
FUSED_CE_CHUNK = 8192  # tokens per chunk: one (chunk, vocab) bf16 logits buffer at a time


@triton.jit
def _ce_rows_kernel(LOGITS, TARGETS, LOSS, V, stride, IGNORE: tl.constexpr,
                    WRITE_GRAD: tl.constexpr, BLOCK_V: tl.constexpr):
    """One row of a (rows, V) bf16 logits chunk: loss = logsumexp - logit[target]
    in fp32 (an online max/sum pass in base 2), and with WRITE_GRAD the gradient
    softmax - onehot written over the logits in bf16. Ignored rows exit early
    with loss 0 and a zero gradient."""
    row = tl.program_id(0)
    t = tl.load(TARGETS + row)
    valid = t != IGNORE
    base = LOGITS + row.to(tl.int64) * stride
    cols = tl.arange(0, BLOCK_V)
    if not valid:
        tl.store(LOSS + row, 0.0)
        if WRITE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=tl.bfloat16)
            for v0 in range(0, V, BLOCK_V):
                idx = v0 + cols
                tl.store(base + idx, zeros, mask=idx < V)
        return
    LOG2E: tl.constexpr = 1.4426950408889634
    LN2: tl.constexpr = 0.6931471805599453
    # finite sentinel, not -inf: a lane that never sees a column (V < BLOCK_V)
    # would otherwise compute exp2(-inf - -inf) = NaN; masked lanes add exactly 0
    m = tl.full((BLOCK_V,), -1.0e30, tl.float32)
    s = tl.zeros((BLOCK_V,), tl.float32)
    for v0 in range(0, V, BLOCK_V):
        vmask = v0 + cols < V
        x = tl.load(base + v0 + cols, mask=vmask, other=-1.0e30).to(tl.float32) * LOG2E
        m_new = tl.maximum(m, x)
        s = s * tl.exp2(m - m_new) + tl.where(vmask, tl.exp2(x - m_new), 0.0)
        m = m_new
    m_row = tl.max(m, 0)
    lse2 = m_row + tl.log2(tl.sum(s * tl.exp2(m - m_row), 0))
    x_t = tl.load(base + t).to(tl.float32)
    tl.store(LOSS + row, lse2 * LN2 - x_t)
    if WRITE_GRAD:
        for v0 in range(0, V, BLOCK_V):
            idx = v0 + cols
            vmask = idx < V
            x = tl.load(base + idx, mask=vmask, other=0.0).to(tl.float32) * LOG2E
            g = tl.exp2(x - lse2) - tl.where(idx == t, 1.0, 0.0)
            tl.store(base + idx, g.to(tl.bfloat16), mask=vmask)


class _LinearCrossEntropy(torch.autograd.Function):
    """sum over rows of cross_entropy(h @ W^T, targets) without materializing the
    (tokens, vocab) logits: per chunk, a bf16 GEMM writes the chunk's logits,
    _ce_rows_kernel turns them into per-row losses and (training) the gradient
    softmax - onehot in place, and two GEMMs consume it for dh and dW. The
    gradients are computed in the forward and scaled by the incoming scalar
    gradient in the backward. Same rounding as the unfused path: bf16 logits,
    fp32 log-sum-exp, a bf16 logits gradient."""

    @staticmethod
    def forward(ctx, h, weight, targets, with_grad):
        T, D = h.shape
        V = weight.shape[0]
        wb = weight.to(torch.bfloat16)
        block_v = 8192 if V > 4096 else (512 if V <= 512 else 4096)
        losses = []
        dhs = []
        dw = torch.zeros(V, D, device=h.device, dtype=torch.float32) if with_grad else None
        for s in range(0, T, FUSED_CE_CHUNK):
            hc = h[s:s + FUSED_CE_CHUNK]
            tc = targets[s:s + FUSED_CE_CHUNK].contiguous()
            logits = hc @ wb.t()
            loss = torch.empty(hc.shape[0], device=h.device, dtype=torch.float32)
            _ce_rows_kernel[(hc.shape[0],)](
                logits, tc, loss, V, logits.stride(0), IGNORE=LOSS_IGNORE_INDEX,
                WRITE_GRAD=with_grad, BLOCK_V=block_v, num_warps=8)
            losses.append(loss)
            if with_grad:  # logits now holds d(loss)/d(logits)
                dhs.append(logits @ wb)
                dw.add_(torch.mm(logits.t(), hc))
        if with_grad:
            ctx.save_for_backward(torch.cat(dhs), dw)
        return torch.cat(losses).sum()

    @staticmethod
    def backward(ctx, grad):
        dh, dw = ctx.saved_tensors
        return dh * grad.to(dh.dtype), dw * grad, None, None


def lm_head_loss(h: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Summed cross-entropy of lm_head(h) against targets (ignore_index rows skipped)."""
    if FUSED_CE and triton is not None and h.is_cuda and h.dtype == torch.bfloat16:
        with_grad = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
        return _LinearCrossEntropy.apply(h, weight, targets, with_grad)
    logits = F.linear(h, weight.to(h.dtype))
    return F.cross_entropy(logits.float(), targets, ignore_index=LOSS_IGNORE_INDEX,
                           reduction="sum")


class ByteLM(nn.Module):
    """Qwen3-shaped byte LM, flat packed (total_tokens,) layout, fused
    qkv/gate_up, untied lm_head (muP)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            Block(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        inv_freq = 1.0 / (
            config.rope_theta
            ** (torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim)
        )
        freqs = torch.outer(
            torch.arange(config.max_position_embeddings, dtype=torch.float32), inv_freq
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(
        self,
        input_ids,
        position_ids,
        cu_seqlens,
        max_seqlen,
        output_router_logits: bool = False,
        targets=None,
        attn_tiles=None,
    ):
        """Logits, or with targets the summed cross-entropy (fused LM head + loss,
        no logits materialized), plus router outputs if requested."""
        x = self.embed_tokens(input_ids)
        autocast_enabled = torch.is_autocast_enabled(x.device.type)
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type)
            if autocast_enabled else x.dtype
        )
        # Embedding is not autocast by PyTorch.  Keeping its fp32 output would
        # promote every residual add back to fp32, doubling activation traffic
        # despite the rest of training being bf16.  Enter the configured
        # autocast dtype once so the residual stream follows the requested
        # mixed-precision policy; non-autocast callers retain fp32 behavior.
        if autocast_enabled:
            x = x.to(dtype=rope_dtype)
        # Every attention layer consumes the same RoPE rows.  Cast them once
        # rather than recasting both tables for q and k in every layer.
        cos = self.cos_cached[position_ids].to(dtype=rope_dtype)
        sin = self.sin_cached[position_ids].to(dtype=rope_dtype)
        rope = (cos, sin, self.cos_cached, self.sin_cached, position_ids)
        router_logits = []
        selected_experts = []
        for layer in self.layers:
            x, layer_router_logits, layer_selected_experts = layer(
                x, rope, cu_seqlens, max_seqlen, attn_tiles=attn_tiles
            )
            if layer_router_logits is not None:
                router_logits.append(layer_router_logits)
                selected_experts.append(layer_selected_experts)
        h = self.norm(x)
        if targets is not None:
            out = lm_head_loss(h, self.lm_head.weight, targets)
        else:
            out = self.lm_head(h)
        if output_router_logits:
            return out, tuple(router_logits), tuple(selected_experts)
        return out


def export_unfused_state_dict(model: ByteLM) -> dict:
    """Fused checkpoint -> separate q/k/v/gate/up layout (for HF/MLX export)."""
    cfg = model.config
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    out = {}
    for key, value in model.state_dict().items():
        if key.endswith("self_attn.qkv_proj.weight"):
            base = key[: -len("qkv_proj.weight")]
            out[base + "q_proj.weight"] = value[:q_dim]
            out[base + "k_proj.weight"] = value[q_dim : q_dim + kv_dim]
            out[base + "v_proj.weight"] = value[q_dim + kv_dim :]
        elif key.endswith("mlp.gate_up_proj.weight"):
            base = key[: -len("gate_up_proj.weight")]
            out[base + "gate_proj.weight"] = value[: cfg.intermediate_size]
            out[base + "up_proj.weight"] = value[cfg.intermediate_size :]
        else:
            out[key] = value
    return out


def _byte_tokenizer_json() -> dict:
    """A stock `tokenizers` fast-tokenizer spec that IS a raw-byte tokenizer:
    byte-level BPE with an EMPTY merge table, vocab = the GPT-2 byte alphabet
    at ids 0..255 (so token id == raw byte value), specials at 256..258, and a
    TemplateProcessing post-processor that prepends <bos> (the training input
    convention). No custom code, no trust_remote_code."""
    # GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to
    # 256+offset codepoints. ByteLevel pre-tokenizer/decoder speak this alphabet.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) \
        + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_char = dict(zip(bs, (chr(c) for c in cs)))
    vocab = {byte_char[b]: b for b in range(256)}
    vocab.update({"<bos>": BOS, "<eos>": EOS, "<pad>": PAD})
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": tid, "content": tok, "single_word": False, "lstrip": False,
             "rstrip": False, "normalized": False, "special": True}
            for tok, tid in (("<bos>", BOS), ("<eos>", EOS), ("<pad>", PAD))
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False,
                          "trim_offsets": True, "use_regex": True},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                       {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "<bos>", "type_id": 0}},
                     {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "<bos>", "type_id": 1}},
                     {"Sequence": {"id": "B", "type_id": 1}}],
            "special_tokens": {"<bos>": {"id": "<bos>", "ids": [BOS], "tokens": ["<bos>"]}},
        },
        "decoder": {"type": "ByteLevel", "add_prefix_space": False,
                    "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None,
                  "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                  "vocab": vocab, "merges": []},
    }


def export_hf(model: ByteLM, out_dir: Path, tokenizer: dict | None = None) -> None:
    """Write a ready-to-load stock Qwen3 or Qwen3-MoE HF directory. tokenizer is
    load_documents' {"spec", "file"}; None means the byte tokenizer."""
    tokenizer = tokenizer or {"spec": BYTE_TOKENIZER, "file": None}
    spec = tokenizer["spec"]
    bos, eos, pad = spec["bos"], spec["eos"], spec["pad"]
    from safetensors.torch import save_file

    cfg = model.config
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = {
        (k if k == "lm_head.weight" else "model." + k): v.contiguous().to(torch.float32)
        for k, v in export_unfused_state_dict(model).items()
    }
    save_file(weights, str(out_dir / "model.safetensors"),
              metadata={"format": "pt"})
    is_moe = cfg.num_experts > 0
    hf_config = {
        "architectures": ["Qwen3MoeForCausalLM" if is_moe else "Qwen3ForCausalLM"],
        "model_type": "qwen3_moe" if is_moe else "qwen3",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "intermediate_size": cfg.intermediate_size,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": cfg.rms_norm_eps,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rope_theta": cfg.rope_theta,
        "rope_scaling": None,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "use_cache": True,
        "bos_token_id": bos,
        "eos_token_id": eos,
        "pad_token_id": pad,
        "torch_dtype": "float32",
    }
    if is_moe:
        hf_config.update({
            "decoder_sparse_step": cfg.decoder_sparse_step,
            "moe_intermediate_size": cfg.moe_intermediate_size,
            "num_experts": cfg.num_experts,
            "num_experts_per_tok": cfg.num_experts_per_tok,
            "norm_topk_prob": cfg.norm_topk_prob,
            "output_router_logits": False,
            "router_aux_loss_coef": cfg.router_aux_loss_coef,
            "mlp_only_layers": list(cfg.mlp_only_layers),
            "use_sliding_window": False,
            "sliding_window": None,
        })
    (out_dir / "config.json").write_text(
        json.dumps(hf_config, indent=2), encoding="utf-8"
    )
    (out_dir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad,
    }, indent=2), encoding="utf-8")
    if tokenizer["file"] is None:
        (out_dir / "tokenizer.json").write_text(
            json.dumps(_byte_tokenizer_json(), ensure_ascii=False), encoding="utf-8")
        names = ("<bos>", "<eos>", "<pad>")
    else:  # the trained BPE, prepending BOS on encode like the training inputs
        from tokenizers import Tokenizer, processors
        hf_tok = Tokenizer.from_file(str(tokenizer["file"]))
        names = SPECIAL_TOKENS
        hf_tok.post_processor = processors.TemplateProcessing(
            single=f"{names[0]} $A", pair=f"{names[0]} $A {names[0]} $B:1",
            special_tokens=[(names[0], bos)])
        hf_tok.save(str(out_dir / "tokenizer.json"))
    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": names[0], "eos_token": names[1], "pad_token": names[2],
        "model_max_length": cfg.max_position_embeddings,
        "clean_up_tokenization_spaces": False,
    }, indent=2), encoding="utf-8")


def enable_triton_gemm_autotune() -> None:
    """Let inductor benchmark its Triton GEMM templates against cuBLAS per shape.

    Inductor's ``is_big_gpu()`` gate (>= 68 SMs) silently disables Triton GEMM
    templates on the 48-SM GB10, so ``mode="max-autotune"`` never actually
    tried them there.  With the gate bypassed and only GEMM autotuning on (the
    compile mode stays "default": no cudagraphs, no pointwise benchmarking),
    Triton wins the output-heavy shapes on sm_121 -- gate_up forward 2.02 ms vs
    cuBLAS 2.70 ms, down-proj addmm 1.24 vs 1.74 ms -- while cuBLAS keeps the
    K=49152 weight-gradient GEMMs: +4.3% dense / +1.0% MoE throughput at the
    default shape.  Costs ~25 s of benchmarking on the first (uncached) compile;
    configs that exceed the 99 KB shared memory are skipped by inductor.
    """
    import torch._inductor.config as inductor_config
    import torch._inductor.utils as inductor_utils

    inductor_utils.is_big_gpu = lambda *args, **kwargs: True
    inductor_config.max_autotune_gemm = True
    inductor_config.max_autotune_gemm_backends = "ATEN,TRITON"


# --------------------------------------------------------------------------- #
# muP: init + per-group lrs
# --------------------------------------------------------------------------- #
def apply_mup_init(
    model: ByteLM,
    *,
    base_dim: int,
    emb_std: float,
    hidden_std: float,
    router_std: float = 0.02,
) -> dict:
    cfg = model.config
    m = cfg.hidden_size / base_dim
    std_in = hidden_std / math.sqrt(m)
    std_writer = std_in / math.sqrt(2 * cfg.num_hidden_layers)
    with torch.no_grad():
        model.embed_tokens.weight.normal_(0.0, emb_std)
        model.lm_head.weight.zero_()
        for block in model.layers:
            block.self_attn.qkv_proj.weight.normal_(0.0, std_in)
            block.self_attn.o_proj.weight.normal_(0.0, std_writer)
            if block.is_sparse:
                block.mlp.experts.gate_up_proj.normal_(0.0, std_in)
                block.mlp.experts.down_proj.normal_(0.0, std_writer)
                block.mlp.gate.weight.normal_(0.0, router_std)
            else:
                block.mlp.gate_up_proj.weight.normal_(0.0, std_in)
                block.mlp.down_proj.weight.normal_(0.0, std_writer)
    return {"width_mult": m, "hidden_init_std": std_in,
            "residual_writer_init_std": std_writer, "emb_init_std": emb_std,
            "lm_head_init": "zero", "router_init_std": router_std}


# --------------------------------------------------------------------------- #
# Muon / AdamW hybrid optimizer
# --------------------------------------------------------------------------- #
if triton is not None:

    @triton.jit
    def _bmm_epilogue_kernel(
        A, B, C, Out, M, N, K,
        sab, sam, sak, sbb, sbk, sbn, scb, scm, scn, sob, som, son,
        alpha, beta, P_PTRS, spm, spn, neg_lr, SQ, sqb, sqt,
        HAS_C: tl.constexpr, UPDATE: tl.constexpr, WRITE_OUT: tl.constexpr,
        ROWSQ: tl.constexpr, SYMMETRIC: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr, CACHE=None,
    ):
        """Out[b] = alpha * A[b] @ B[b] + beta * C[b]; fp32 accumulation,
        arbitrary strides, tiles must divide M/N/K (checked by the caller).
        With UPDATE, the result (rounded to Out's dtype as it would be stored)
        is applied to an fp32 parameter, P[b] += neg_lr * result, P[b] at
        address P_PTRS[b] with element strides (spm, spn). CACHE optionally
        refreshes a BF16 copy of the updated FP32 weight. With WRITE_OUT it is
        also written to Out (used by sharded Muon to exchange the bf16 updates).
        With ROWSQ, each tile also stores the sums of squares of its (rounded)
        result along one axis: ROWSQ=1 sums over the tile's columns into
        SQ[b, pid_n, rows], ROWSQ=2 sums over its rows into SQ[b, pid_m, cols].
        Every program owns its SQ slots, so there are no atomics and the caller's
        reduction over the tile axis is deterministic."""
        pid = tl.program_id(0)
        bid = tl.program_id(1)
        if SYMMETRIC:
            # Triangular tile number i*(i+1)/2 + j where j <= i.
            pid_m = ((tl.sqrt((8 * pid + 1).to(tl.float32)) - 1.) * 0.5).to(tl.int32)
            pid_n = pid - pid_m * (pid_m + 1) // 2
        else:
            num_pid_m = tl.cdiv(M, BLOCK_M)
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        a_ptrs = A + bid * sab + rm[:, None] * sam + rk[None, :] * sak
        b_ptrs = B + bid * sbb + rk[:, None] * sbk + rn[None, :] * sbn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * sak
            b_ptrs += BLOCK_K * sbk
        acc = acc * alpha
        if HAS_C:
            c = tl.load(C + bid * scb + rm[:, None] * scm + rn[None, :] * scn)
            acc = acc + beta * c.to(tl.float32)
        if UPDATE:
            rounded = acc.to(Out.dtype.element_ty)
            if WRITE_OUT:
                out_ptrs = Out + bid * sob + rm[:, None] * som + rn[None, :] * son
                tl.store(out_ptrs, rounded)
            upd = rounded.to(tl.float32)
            p_base = tl.load(P_PTRS + bid).to(tl.pointer_type(tl.float32))
            p_ptrs = p_base + rm[:, None] * spm + rn[None, :] * spn
            value = tl.load(p_ptrs) + neg_lr * upd
            tl.store(p_ptrs, value)
            if CACHE is not None:
                shadow = tl.load(CACHE + bid).to(tl.pointer_type(tl.bfloat16))
                tl.store(shadow + rm[:, None] * spm + rn[None, :] * spn, value.to(tl.bfloat16))
        else:
            out_ptrs = Out + bid * sob + rm[:, None] * som + rn[None, :] * son
            rounded = acc.to(Out.dtype.element_ty)
            tl.store(out_ptrs, rounded)
            if SYMMETRIC:
                if pid_m != pid_n:
                    mirror = Out + bid * sob + rn[:, None] * som + rm[None, :] * son
                    tl.store(mirror, tl.trans(rounded))
        if ROWSQ == 1:
            r = acc.to(Out.dtype.element_ty).to(tl.float32)
            tl.store(SQ + bid * sqb + pid_n * sqt + rm, tl.sum(r * r, axis=1))
        if ROWSQ == 2:
            r = acc.to(Out.dtype.element_ty).to(tl.float32)
            tl.store(SQ + bid * sqb + pid_m * sqt + rn, tl.sum(r * r, axis=0))


if triton is not None:

    @triton.jit
    def _apply_bf16_update_kernel(
        O, P_PTRS, R, C, sob, sor, soc, neg_lr,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, CACHE=None,
    ):
        """P[b] += neg_lr * O[b]: O is a (B, R, C) bf16 stack with arbitrary
        strides, P[b] a contiguous fp32 (R, C) parameter at address P_PTRS[b]."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        bid = tl.program_id(2)
        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (rr < R)[:, None] & (rc[None, :] < C)
        o = tl.load(O + bid * sob + rr[:, None] * sor + rc[None, :] * soc,
                    mask=mask, other=0.0).to(tl.float32)
        p_base = tl.load(P_PTRS + bid).to(tl.pointer_type(tl.float32))
        p_ptrs = p_base + rr[:, None] * C + rc[None, :]
        p = tl.load(p_ptrs, mask=mask, other=0.0)
        value = p + neg_lr * o
        tl.store(p_ptrs, value, mask=mask)
        if CACHE is not None:
            shadow = tl.load(CACHE + bid).to(tl.pointer_type(tl.bfloat16))
            tl.store(shadow + rr[:, None] * C + rc[None, :], value.to(tl.bfloat16), mask=mask)


def _apply_bf16_update(ortho, p_ptrs, neg_lr: float) -> None:
    """One pass applying a (B, R, C) bf16 orthogonalized update to fp32 params."""
    batch, rows, cols = ortho.shape
    grid = (triton.cdiv(rows, 64), triton.cdiv(cols, 128), batch)
    cache = None
    if p_ptrs.ndim == 2:
        p_ptrs, cache = p_ptrs.unbind()
    _apply_bf16_update_kernel[grid](
        ortho, p_ptrs, rows, cols, *ortho.stride(), float(neg_lr),
        BLOCK_R=64, BLOCK_C=128, CACHE=cache, num_warps=8,
    )


if triton is not None:

    @triton.jit
    def _row_scaled_update_kernel(
        O, S, P_PTRS, R, C, sob, sor, soc, neg_lr,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        """P[b] += neg_lr * S[b, row] * O[b]: O is a (B, R, C) stack with
        arbitrary strides, S a contiguous fp32 (B, R) table of per-row scales,
        P[b] a contiguous fp32 (R, C) parameter at address P_PTRS[b]."""
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        bid = tl.program_id(2)
        rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        row_mask = rr < R
        mask = row_mask[:, None] & (rc[None, :] < C)
        o = tl.load(O + bid * sob + rr[:, None] * sor + rc[None, :] * soc,
                    mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(S + bid * R + rr, mask=row_mask, other=0.0)
        p_base = tl.load(P_PTRS + bid).to(tl.pointer_type(tl.float32))
        p_ptrs = p_base + rr[:, None] * C + rc[None, :]
        p = tl.load(p_ptrs, mask=mask, other=0.0)
        tl.store(p_ptrs, p + neg_lr * (scale[:, None] * o), mask=mask)


def _row_scaled_update(ortho, scale, p_ptrs, neg_lr: float) -> None:
    """One pass over the orthogonalized stack: every parameter row gets its own
    step size (NorMuon). Reads bf16 ortho once, reads and writes fp32 params."""
    batch, rows, cols = ortho.shape
    grid = (triton.cdiv(rows, 64), triton.cdiv(cols, 128), batch)
    _row_scaled_update_kernel[grid](
        ortho, scale, p_ptrs, rows, cols, *ortho.stride(), float(neg_lr),
        BLOCK_R=64, BLOCK_C=128, num_warps=8,
    )


if triton is not None:

    @triton.jit
    def _momentum_stage_kernel(G, V, U, n, w_v, w_u, BLOCK: tl.constexpr, PEER=None):
        """v <- lerp(v, g, w_v) in place (fp32); u <- lerp(g, v_new, w_u)
        stored in U's dtype. Uses torch.lerp's weight<0.5 formula for the
        first and its weight>=0.5 formula for the second, so the results are
        bit-identical to the two-pass torch version for momentum >= 0.5."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(G + offs, mask=mask, other=0.0)
        if PEER is not None:
            other = tl.load(PEER + offs, mask=mask, other=0.0)
            g = g.to(tl.float32) * 0.5 + other.to(tl.float32) * 0.5
        v = tl.load(V + offs, mask=mask, other=0.0)
        v_new = v + w_v * (g - v)
        u = v_new - (v_new - g) * (1.0 - w_u)
        tl.store(V + offs, v_new, mask=mask)
        tl.store(U + offs, u.to(U.dtype.element_ty), mask=mask)


def _momentum_stage_supported(g, v, u, momentum: float) -> bool:
    return (
        triton is not None and g.is_cuda
        and g.is_contiguous() and v.is_contiguous() and u.is_contiguous()
        and g.dtype == torch.float32 and v.dtype == torch.float32
        and 1.0 - momentum < 0.5 <= momentum
    )


def _momentum_stage(g, v, u, momentum: float, peer=None) -> None:
    """One fused pass: momentum buffer update + Nesterov update staged as
    bf16. Saves re-reading g and v (the step is bandwidth bound on GB10)."""
    n = g.numel()
    grid = (triton.cdiv(n, 4096),)
    _momentum_stage_kernel[grid](
        g.view(-1), v.view(-1), u.view(-1), n, 1.0 - momentum, momentum,
        PEER=peer, BLOCK=4096, num_warps=8,
    )


def _bmm_epilogue_supported(rows: int, cols: int) -> bool:
    """The Triton path needs tiles that divide the (rows <= cols) NS operands.
    Every product in the iteration is (rows x rows) @ (rows x cols) or the
    (rows x cols) @ (cols x rows) Gram matrix, so this covers all three."""
    return triton is not None and rows > 0 and cols > 0 and rows % 32 == 0 and cols % 64 == 0


def _bmm_epilogue(A, B, out, *, C=None, alpha=1.0, beta=0.0, update=None, write_out=False,
                  rowsq=0, symmetric=False):
    """out = alpha * bmm(A, B) + beta * C with a fixed, shape-derived tile
    config.  No autotuning: every DDP rank must pick the same kernel so the
    Muon updates stay bit-identical across ranks. update = (param pointer
    table (B,) int64, or (2, B) when its second row points to BF16 copies,
    row stride, col stride, -lr): apply the result (rounded
    to out's dtype) to fp32 parameters (and also write out when write_out=True).
    symmetric=True requires a symmetric result (Gram or its polynomial).
    rowsq = 1 / 2: also return the fp32 sums of squares of out along its last /
    second-to-last axis, shape (B, m) / (B, n), gathered in the same pass."""
    batch, m, k = A.shape
    n = B.shape[-1]
    # Supported widths can end in a 64-column tile (e.g. 576).
    block_m = 128 if m % 128 == 0 else (64 if m % 64 == 0 else 32)
    block_n = 256 if n % 256 == 0 else (128 if n % 128 == 0 else (64 if n % 64 == 0 else 32))
    block_k = 64 if k % 64 == 0 else 32
    if not symmetric and m <= 512 and n % 128 == 0:
        block_n, block_k = 128, 32
    if symmetric:
        # The first two products of Newton-Schulz are symmetric. Compute
        # one triangle using the same K order, mirror off-diagonal tiles.
        assert m == n and update is None and not rowsq
        block_n = block_m
        if m <= 512:
            block_k = 32
    if C is None:
        C, strides_c = out, (0, 0, 0)
    else:
        strides_c = C.stride()
    tiles_m = m // block_m
    grid = (tiles_m * (tiles_m + 1) // 2 if symmetric else tiles_m * (n // block_n), batch)
    p_ptrs, spm, spn, neg_lr = update if update is not None else (out, 0, 0, 0.0)
    if rowsq:  # one slot per (tile along the summed axis, entry of the kept axis)
        tiles, kept = (n // block_n, m) if rowsq == 1 else (tiles_m, n)
        sq = torch.empty((batch, tiles, kept), device=out.device, dtype=torch.float32)
    else:
        sq, tiles, kept = out, 0, 0
    cache = None
    if update is not None and p_ptrs.ndim == 2:
        p_ptrs, cache = p_ptrs.unbind()
    _bmm_epilogue_kernel[grid](
        A, B, C, out, m, n, k,
        *A.stride(), *B.stride(), *strides_c, *out.stride(),
        float(alpha), float(beta), p_ptrs, spm, spn, float(neg_lr),
        sq, tiles * kept, kept,
        HAS_C=C is not out, UPDATE=update is not None, WRITE_OUT=write_out, ROWSQ=rowsq, SYMMETRIC=symmetric,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8, CACHE=cache,
        num_warps=8 if block_n == 256 and block_m == 128 else 4,
        num_stages=3 if block_n == 256 else 4,
    )
    return (out, sq.sum(dim=1)) if rowsq else out


# Minimax bf16-safe degree-5 odd polynomials (Amsel et al., arXiv:2505.16932,
# "The Polar Express"), 5-step schedule with 1.01 safety factor baked in.
_POLAR_EXPRESS_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def _newtonschulz5_batched(X: torch.Tensor, steps: int = 5, update=None,
                           row_sq: bool = False, write_out: bool = False,
                           polar_express: bool = False):
    """Orthogonalize a (B, r, c) stack of same-shape matrices (one bmm chain
    per iteration -- the step is kernel-launch-bound on GB10 otherwise).

    The staging stack is disposable, so normalize it in place and ping-pong
    explicit output buffers across iterations. Besides avoiding allocator work,
    this preserves the transpose-friendly layout of tall expert matrices.

    On CUDA the three products run through a Triton batched GEMM with the
    alpha*A@B + beta*C epilogue fused in: cuBLAS's batched bf16 heuristics on
    GB10 (sm_121) pick 32x32 wmma kernels (~19 TFLOP/s) and baddbmm copies X
    into the output before accumulating; the Triton kernel reaches 50-60
    TFLOP/s with the same fp32-accumulate math.  Other devices/shapes use the
    cuBLAS chain.

    update = (param pointer table, neg_lr): on the Triton path the last product
    is applied straight to the fp32 parameters (p += neg_lr * result, see
    _bmm_epilogue) and nothing is returned (unless write_out=True, in which case
    the contiguous bf16 output tensor is also returned for DDP update exchange).

    row_sq=True (NorMuon) returns (result, sq): sq is the fp32 (B, r) sum of
    squares of every row of the result, gathered inside the last product on the
    Triton path, or None on the cuBLAS path (the caller then computes it).
    """
    if polar_express:
        if steps != len(_POLAR_EXPRESS_COEFFS):
            raise ValueError(
                f"polar_express requires steps={len(_POLAR_EXPRESS_COEFFS)}, got {steps}"
            )
        coeffs = _POLAR_EXPRESS_COEFFS
    else:
        coeffs = ((3.4445, -4.7750, 2.0315),) * steps
    # Finish all five iterations on a group of matrices before moving
    # to the next. A pair of 8 MiB bf16 buffers leaves room in the GB10's
    # L2 for the square products. Keep a single contiguous output for DDP.
    batch, rows, cols = X.shape
    use_triton = X.is_cuda and _bmm_epilogue_supported(min(rows, cols), max(rows, cols))
    work = torch.empty_like(X)
    tile = batch
    if use_triton and steps > 0 and batch >= 32 and X.dtype == torch.bfloat16:
        capacity = (4 * 1024 * 1024) // (rows * cols)
        tile = max(4, 1 << max(0, capacity.bit_length() - 1))
    if batch <= tile:
        return _ns_group(X, work, coeffs, use_triton, update, row_sq, write_out, polar_express)

    squares = []
    for start in range(0, batch, tile):
        part = slice(start, start + tile)
        target = None
        if update is not None:
            ptrs, neg_lr, strides = update
            target = (ptrs[..., part], neg_lr, strides)
        result = _ns_group(X[part], work[part], coeffs, True, target, row_sq,
                           write_out, polar_express)
        if row_sq and target is None:
            squares.append(result[1])
    if update is not None and not write_out:
        return None
    out = work if steps % 2 else X
    return (out, torch.cat(squares)) if squares else out


def _ns_group(X, next_X, coeffs, use_triton, update, row_sq, write_out, polar_express):
    steps = len(coeffs)
    sq = None
    transpose_needed = X.shape[-2] > X.shape[-1]
    if transpose_needed:
        X, next_X = X.mT, next_X.mT
    if polar_express:
        X.div_(X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    else:
        X.div_(X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    A = torch.empty(
        X.shape[0], X.shape[1], X.shape[1],
        device=X.device, dtype=X.dtype,
    )
    B = torch.empty_like(A)
    for i in range(steps):
        a, b, c = coeffs[i]
        if use_triton:
            _bmm_epilogue(X, X.mT, A, symmetric=True)
            _bmm_epilogue(A, A, B, C=A, alpha=c, beta=b, symmetric=True)
            if update is not None and i == steps - 1:
                # parameters are (rows, cols); X is their transpose when transposed
                p_ptrs, neg_lr, (sp_r, sp_c) = update
                spm, spn = (sp_c, sp_r) if transpose_needed else (sp_r, sp_c)
                _bmm_epilogue(B, X, next_X, C=X, alpha=1.0, beta=a,
                              update=(p_ptrs, spm, spn, neg_lr), write_out=write_out)
                return (next_X.mT if transpose_needed else next_X) if write_out else None
            if row_sq and i == steps - 1:
                # the result's rows are this product's columns when transposed
                _, sq = _bmm_epilogue(B, X, next_X, C=X, alpha=1.0, beta=a,
                                      rowsq=2 if transpose_needed else 1)
            else:
                _bmm_epilogue(B, X, next_X, C=X, alpha=1.0, beta=a)
        else:
            torch.bmm(X, X.mT, out=A)
            torch.baddbmm(A, A, A, beta=b, alpha=c, out=B)
            torch.baddbmm(X, B, X, beta=a, alpha=1.0, out=next_X)
        X, next_X = next_X, X
    if transpose_needed:
        X = X.mT
    return (X, sq) if row_sq else X


class MuonAdamWHybrid(torch.optim.Optimizer):
    """Muon groups (use_muon=True; 2-D matrices, NO weight decay) + AdamW
    groups, in one optimizer so a single LRScheduler drives both (per-group
    ratios are preserved -- schedulers scale each group from its initial_lr).
    normuon=True on a Muon group turns its update into NorMuon's."""

    def __init__(self, param_groups):
        defaults = dict(lr=1e-4, weight_decay=0.0, use_muon=False, momentum=0.95,
                        nesterov=True, ns_steps=5, betas=(0.9, 0.99), eps=1e-8,
                        normuon=False, normuon_beta2=0.95, shard_muon=True,
                        polar_express=False)
        super().__init__(param_groups, defaults)
        self._expert_views = [p._expert_view for group in self.param_groups
                              for p in group["params"] if hasattr(p, "_expert_view")]

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for view in self._expert_views:
            if set_to_none:
                view.grad = None
            elif view.grad is not None:
                view.grad.zero_()

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.__dict__.pop("_row_ms_cache", None)  # the loaded state replaced the stacks

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            (self._muon_group if group["use_muon"] else self._adamw_group)(group)
        return loss

    def _param_ptrs(self, items, batch_sizes):
        """Table of FP32 weight addresses, optionally paired with the BF16
        views refreshed by the same update. Neither moves between steps."""
        params = [p for p, _, _ in items]
        cached_views = hasattr(params[0], "_expert_view")
        views = [p._expert_view for p in params] if cached_views else []
        cache = self.__dict__.setdefault("_ptr_cache", {})
        key = tuple((p.data_ptr(), n, p.stride(0)) for p, n in zip(
            params + views, batch_sizes * (2 if cached_views else 1)))
        if key not in cache:
            def addresses(group):
                return [p.data_ptr() + i * p.stride(0) * p.element_size()
                        for p, count in zip(group, batch_sizes) for i in range(count)]
            ptrs = addresses(params)
            if cached_views:
                ptrs = [ptrs, addresses(views)]
            cache[key] = torch.tensor(ptrs, dtype=torch.int64, device=params[0].device)
        return cache[key]

    def _stage_muon_items(self, group, items, batch_sizes, ndim, rows, cols):
        momentum = group["momentum"]
        stacked = torch.empty(
            (sum(batch_sizes), rows, cols), device=items[0][0].device,
            dtype=torch.bfloat16,
        )
        offset = 0
        for (p, g, v), batch_size in zip(items, batch_sizes):
            if ndim == 2:
                g, v = g.unsqueeze(0), v.unsqueeze(0)
            staged = stacked[offset : offset + batch_size]
            if group["nesterov"] and _momentum_stage_supported(g, v, staged, momentum):
                _momentum_stage(g, v, staged, momentum)
            else:
                v.lerp_(g, 1 - momentum)
                if group["nesterov"]:
                    torch.lerp(g, v, momentum, out=staged)
                else:
                    staged.copy_(v)
            offset += batch_size
        return stacked

    def _queue_expert_grads(self, params, rank):
        # Use the same layer ownership as ordinary sharded Muon. Both ranks
        # send the peer's half and keep only the gradients needed for their
        # own orthogonalizations. Queue all transfers before the first wait.
        half = len(params) // 2
        peer = 1 - rank
        for i in range(half):
            local, remote = params[i + rank * half], params[i + peer * half]
            send = remote._expert_view.grad
            recv = torch.empty_like(send)
            reqs = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, send, peer),
                dist.P2POp(dist.irecv, recv, peer),
            ])
            yield local, remote, recv, reqs

    def _step_expert_shards(self, group, jobs, rank, pending):
        # Stream one bank at a time. The fused first pass adds the two
        # already-BF16 gradients in FP32 before updating the FP32 momentum.
        peer = 1 - rank
        for p, remote, recv, reqs in jobs:
            g = p._expert_view.grad
            batch, rows, cols = p.shape
            lr = group["lr"] * max(1, rows / cols) ** 0.5
            state = self.state[p]
            if "v" not in state:
                state["v"] = torch.zeros_like(p)
            staged = torch.empty_like(g)
            for req in reqs:
                req.wait()
            _momentum_stage(g, state["v"], staged, group["momentum"], recv)
            ptrs = self._param_ptrs([(p, None, None)], [batch])
            out = _newtonschulz5_batched(
                staged, steps=group["ns_steps"], update=(ptrs, -lr, (cols, 1)),
                write_out=True, polar_express=group.get("polar_express", False),
            )
            other = torch.empty_like(out)
            handles = dist.batch_isend_irecv([
                dist.P2POp(dist.isend, out, peer),
                dist.P2POp(dist.irecv, other, peer),
            ])
            pending.append((handles, [([(remote, None, None)], [batch], other)], lr, out))

    def _muon_group(self, group):
        params = [p for p in group["params"] if p.grad is not None or hasattr(p, "_expert_view")]
        if not params:
            return
        by_shape_raw: dict[tuple[int, int, int], list] = {}
        for p in params:
            if p.ndim not in (2, 3):
                raise ValueError(f"Muon requires 2-D or 3-D parameters, got {p.shape}")
            by_shape_raw.setdefault((p.ndim, p.shape[-2], p.shape[-1]), []).append(p)

        distributed = (
            group.get("shard_muon", True)
            and dist.is_available() and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        rank = dist.get_rank() if distributed else 0
        world_size = dist.get_world_size() if distributed else 1
        pending_muon = []
        pending_normuon = []

        jobs = []
        for shape, ps in list(by_shape_raw.items()):
            if not hasattr(ps[0], "_expert_view"):
                continue
            del by_shape_raw[shape]
            if not any(p._expert_view.grad is not None for p in ps):
                continue
            if (world_size != 2 or group["normuon"] or not group["nesterov"]
                    or not 0.5 < group["momentum"] <= 1
                    or any(p._expert_view.grad is None for p in ps)):
                raise RuntimeError("Incompatible optimizer state or missing sharded expert gradient")
            jobs.extend(self._queue_expert_grads(ps, rank))

        for (ndim, rows, cols), shape_params in by_shape_raw.items():
            batch_sizes = [1 if ndim == 2 else p.shape[0] for p in shape_params]
            can_shard = (
                distributed
                and triton is not None
                and shape_params[0].is_cuda
                and _bmm_epilogue_supported(min(rows, cols), max(rows, cols))
                and len(shape_params) >= world_size
                and len(shape_params) % world_size == 0
                and len(set(batch_sizes)) == 1
                and all(p.dtype == torch.float32 and p.is_contiguous() for p in shape_params)
            )
            if can_shard:
                chunk_len = len(shape_params) // world_size
                my_start = rank * chunk_len
                my_params = shape_params[my_start : my_start + chunk_len]
                my_bs = batch_sizes[my_start : my_start + chunk_len]
                my_items = []
                for p in my_params:
                    state = self.state[p]
                    if "v" not in state:
                        state["v"] = torch.zeros_like(p, dtype=torch.float32)
                    my_items.append((p, p.grad.float(), state["v"]))
                stacked = self._stage_muon_items(group, my_items, my_bs, ndim, rows, cols)
                lr = group["lr"] * max(1, rows / cols) ** 0.5
                if group["normuon"]:
                    my_ortho, my_scale = self._normuon_compute(group, my_items, my_bs, stacked)
                    _row_scaled_update(my_ortho, my_scale, self._param_ptrs(my_items, my_bs), -lr)
                    send_o = my_ortho if my_ortho.is_contiguous() else my_ortho.contiguous()
                    send_s = my_scale if my_scale.is_contiguous() else my_scale.contiguous()
                    if world_size == 2:
                        peer = 1 - rank
                        peer_start = peer * chunk_len
                        peer_items = [(p, None, None) for p in shape_params[peer_start : peer_start + chunk_len]]
                        peer_bs = batch_sizes[peer_start : peer_start + chunk_len]
                        recv_o = torch.empty_like(send_o)
                        recv_s = torch.empty_like(send_s)
                        reqs = dist.batch_isend_irecv([
                            dist.P2POp(dist.isend, send_o, peer),
                            dist.P2POp(dist.irecv, recv_o, peer),
                            dist.P2POp(dist.isend, send_s, peer),
                            dist.P2POp(dist.irecv, recv_s, peer),
                        ])
                        pending_normuon.append((reqs, [(peer_items, peer_bs, recv_o, recv_s)], lr, (send_o, send_s)))
                    else:
                        all_o = torch.empty((world_size, *send_o.shape), device=send_o.device, dtype=send_o.dtype)
                        all_s = torch.empty((world_size, *send_s.shape), device=send_s.device, dtype=send_s.dtype)
                        req_o = dist.all_gather_into_tensor(all_o, send_o, async_op=True)
                        req_s = dist.all_gather_into_tensor(all_s, send_s, async_op=True)
                        slices = []
                        for r in range(world_size):
                            if r == rank:
                                continue
                            rs = r * chunk_len
                            slices.append((
                                [(p, None, None) for p in shape_params[rs : rs + chunk_len]],
                                batch_sizes[rs : rs + chunk_len], all_o[r], all_s[r],
                            ))
                        pending_normuon.append(([req_o, req_s], slices, lr, (send_o, send_s)))
                    continue

                # Standard sharded Muon: apply local shard in last NS epilogue AND write bf16 out
                update = (self._param_ptrs(my_items, my_bs), -lr, (cols, 1))
                pe_kw = {"polar_express": True} if group.get("polar_express", False) else {}
                my_ortho = _newtonschulz5_batched(
                    stacked, steps=group["ns_steps"], update=update, write_out=True, **pe_kw,
                )
                send_o = my_ortho if my_ortho.is_contiguous() else my_ortho.contiguous()
                if world_size == 2:
                    peer = 1 - rank
                    peer_start = peer * chunk_len
                    peer_items = [(p, None, None) for p in shape_params[peer_start : peer_start + chunk_len]]
                    peer_bs = batch_sizes[peer_start : peer_start + chunk_len]
                    recv_o = torch.empty_like(send_o)
                    reqs = dist.batch_isend_irecv([
                        dist.P2POp(dist.isend, send_o, peer),
                        dist.P2POp(dist.irecv, recv_o, peer),
                    ])
                    pending_muon.append((reqs, [(peer_items, peer_bs, recv_o)], lr, send_o))
                else:
                    all_o = torch.empty((world_size, *send_o.shape), device=send_o.device, dtype=send_o.dtype)
                    req = dist.all_gather_into_tensor(all_o, send_o, async_op=True)
                    slices = []
                    for r in range(world_size):
                        if r == rank:
                            continue
                        rs = r * chunk_len
                        slices.append((
                            [(p, None, None) for p in shape_params[rs : rs + chunk_len]],
                            batch_sizes[rs : rs + chunk_len], all_o[r],
                        ))
                    pending_muon.append(([req], slices, lr, send_o))
                continue

            # Unsharded path (single-rank, CPU, or indivisible shape group)
            items = []
            for p in shape_params:
                state = self.state[p]
                if "v" not in state:
                    state["v"] = torch.zeros_like(p, dtype=torch.float32)
                items.append((p, p.grad.float(), state["v"]))
            stacked = self._stage_muon_items(group, items, batch_sizes, ndim, rows, cols)
            # aspect-ratio factor; also what makes Muon lr width-invariant
            lr = group["lr"] * max(1, rows / cols) ** 0.5
            fusable = stacked.is_cuda and all(
                p.dtype == torch.float32 and p.is_contiguous() for p, _, _ in items)
            if group["normuon"]:
                self._normuon_update(group, items, batch_sizes, stacked, lr, fusable)
                continue
            update = None
            if fusable:
                update = (self._param_ptrs(items, batch_sizes), -lr, (cols, 1))
            pe_kw = {"polar_express": True} if group.get("polar_express", False) else {}
            ortho = _newtonschulz5_batched(
                stacked, steps=group["ns_steps"], update=update, **pe_kw,
            )
            if ortho is None:  # applied to the parameters in the last NS product
                continue
            if ndim == 2:
                ortho_updates = list(ortho.unbind(0))
            else:
                ortho_updates = list(ortho.split(batch_sizes, dim=0))
            torch._foreach_add_(
                [p for p, _, _ in items],
                ortho_updates,
                alpha=-lr,
            )

        self._step_expert_shards(group, jobs, rank, pending_muon)
        # Finish overlapped peer update exchanges and apply peer shards
        for reqs, slices, lr, _keepalive in pending_muon:
            for req in reqs:
                req.wait()
            for peer_items, peer_bs, buf in slices:
                _apply_bf16_update(buf, self._param_ptrs(peer_items, peer_bs), -lr)
        for reqs, slices, lr, _keepalive in pending_normuon:
            for req in reqs:
                req.wait()
            for peer_items, peer_bs, buf, scale in slices:
                _row_scaled_update(buf, scale, self._param_ptrs(peer_items, peer_bs), -lr)

    def _row_ms(self, items, batch_sizes, rows):
        """(B, rows) fp32 running mean square of every row's orthogonalized
        update, for one stack of same-shape matrices. state[p]["row_ms"] is each
        parameter's slice of it (a view, so checkpoints carry it per parameter);
        the stack is rebuilt from those slices after a load_state_dict."""
        cache = self.__dict__.setdefault("_row_ms_cache", {})
        key = tuple(id(p) for p, _, _ in items)
        stack = cache.get(key)
        if stack is None:
            device = items[0][0].device
            parts = []
            for (p, _, _), batch_size in zip(items, batch_sizes):
                part = self.state[p].get("row_ms")
                if part is None:
                    part = torch.zeros((batch_size, rows), device=device,
                                       dtype=torch.float32)
                parts.append(part)
            stack = torch.cat(parts)
            offset = 0
            for (p, _, _), batch_size in zip(items, batch_sizes):
                self.state[p]["row_ms"] = stack[offset : offset + batch_size]
                offset += batch_size
            cache[key] = stack
        return stack

    def _normuon_compute(self, group, items, batch_sizes, stacked):
        """Compute orthogonalized updates and per-row NorMuon scales."""
        rows, cols = stacked.shape[-2:]
        pe_kw = {"polar_express": True} if group.get("polar_express", False) else {}
        ortho, row_sq = _newtonschulz5_batched(
            stacked, steps=group["ns_steps"], row_sq=True, **pe_kw,
        )
        if row_sq is None:
            row_sq = ortho.float().square().sum(dim=-1)
        row_ms = self._row_ms(items, batch_sizes, rows)
        row_ms.lerp_(row_sq / cols, 1 - group["normuon_beta2"])
        # A uniform factor on row_ms cancels in the norm restore below, so the
        # zero-initialized average needs no bias correction.
        scale = row_ms.clamp_min(1e-20).rsqrt_()
        scaled_sq = (scale.square() * row_sq).sum(dim=-1, keepdim=True)
        # an all-zero update (unused expert) keeps scale * O = 0 instead of NaN
        scale *= (row_sq.sum(dim=-1, keepdim=True) / scaled_sq.clamp_min(1e-30)).sqrt_()
        return ortho, scale

    def _normuon_update(self, group, items, batch_sizes, stacked, lr, fusable):
        """NorMuon (arXiv:2510.05491): divide every row (neuron) of the
        orthogonalized update by the running RMS of that row's past updates,
        then restore each matrix's Frobenius norm, so the step keeps Muon's
        size and only its split across rows changes.

        The row sums of squares come out of the last Newton-Schulz product, and
        both norms follow from them (||O||^2 = sum_i sq_i, ||scaled O||^2 =
        sum_i scale_i^2 sq_i), so the matrices are touched once more only: a
        single pass that applies row-scaled O to the parameters."""
        ortho, scale = self._normuon_compute(group, items, batch_sizes, stacked)
        if fusable and triton is not None:
            _row_scaled_update(ortho, scale, self._param_ptrs(items, batch_sizes), -lr)
            return
        updates = ortho.float() * scale.unsqueeze(-1)
        if items[0][0].ndim == 2:
            updates = list(updates.unbind(0))
        else:
            updates = list(updates.split(batch_sizes, dim=0))
        torch._foreach_add_([p for p, _, _ in items], updates, alpha=-lr)

    def _adamw_group(self, group):
        beta1, beta2 = group["betas"]
        lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
        params = [p for p in group["params"] if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]
        exp_avgs, exp_avg_sqs = [], []
        for p in params:
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            state["step"] += 1
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
        t = self.state[params[0]]["step"]
        if (
            params[0].is_cuda
            and hasattr(torch, "_fused_adamw_")
            and all(p.dtype == torch.float32 and g.dtype == torch.float32 for p, g in zip(params, grads))
        ):
            step_cache = self.__dict__.setdefault("_adamw_step_t", {})
            dev = params[0].device
            step_t = step_cache.get(dev)
            if step_t is None:
                step_t = torch.zeros((), device=dev, dtype=torch.float32)
                step_cache[dev] = step_t
            step_t.fill_(float(t))
            torch._fused_adamw_(
                params, grads, exp_avgs, exp_avg_sqs, [], [step_t] * len(params),
                lr=lr, beta1=beta1, beta2=beta2, weight_decay=wd, eps=eps,
                amsgrad=False, maximize=False,
            )
            return
        torch._foreach_mul_(exp_avgs, beta1)
        torch._foreach_add_(exp_avgs, grads, alpha=1 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1 - beta2)
        if wd != 0:
            torch._foreach_mul_(params, 1 - lr * wd)
        denom = torch._foreach_div(exp_avg_sqs, 1 - beta2**t)
        torch._foreach_sqrt_(denom)
        torch._foreach_add_(denom, eps)
        torch._foreach_addcdiv_(params, exp_avgs, denom, value=-(lr / (1 - beta1**t)))


# AdamW beta2 reference point: 0.99 at 98,304 tokens per optimizer step (two
# ranks at the default --tokens-per-batch), validated at the 0.6B shape.
ADAMW_BETA2_REF = 0.99
ADAMW_BETA2_REF_TOKENS = 2 * 49152


def scaled_adamw_beta2(tokens_per_step: int) -> float:
    """beta2 whose second-moment half-life, measured in tokens, equals the
    reference's (arXiv:2507.07101: beta2* = beta2 ** (B*/B))."""
    return ADAMW_BETA2_REF ** (tokens_per_step / ADAMW_BETA2_REF_TOKENS)



def _refresh_expert_views(bank, incompatible_keys=None):
    # Keep the cast off the steady-state path, including after resume. These
    # leaf tensors do not belong to the state dict or DDP's gradient buckets.
    with torch.no_grad():
        for master, view in zip((bank.gate_up_proj, bank.down_proj), bank._bf16_views):
            view.copy_(master)
            view.grad = None


def _expert_exchange_supported(model, shard_muon, normuon, momentum):
    """Only BF16 expert matmuls with a two-way, whole-layer Muon shard.
    No lossy conversion of FP32 gradients (e.g. the FP8 weight gradient).
    Skip small banks where launch overhead can dominate the exchange."""
    cfg = model.config
    if (not shard_muon or normuon or not 0.5 < momentum <= 1 or FP8_MLP
            or not FUSED_SWIGLU or cfg.num_experts_per_tok < 2 or not cfg.num_experts
            or dist.get_world_size() != 2 or cfg.hidden_size % 64
            or cfg.moe_intermediate_size % 32):
        return False
    banks = [layer.mlp.experts for layer in model.layers if layer.is_sparse]
    if not banks or len(banks) % 2 or banks[0].down_proj.numel() < 2**21:
        return False
    return all(p.requires_grad and p.is_cuda and p.is_contiguous() and p.dtype == torch.float32
               and _bmm_epilogue_supported(min(p.shape[1:]), max(p.shape[1:]))
               for bank in banks for p in bank.parameters())


def _wrap_ddp(model, *, shard_muon, normuon, momentum):
    # DDP still broadcasts the FP32 masters at construction. It only installs
    # gradient reducers for trainable leaves. The sharded optimizer owns the
    # remaining gradients directly and refreshes the BF16 views in its epilogue.
    banks = []
    if _expert_exchange_supported(model, shard_muon, normuon, momentum):
        banks = [layer.mlp.experts for layer in model.layers if layer.is_sparse]
        for bank in banks:
            bank.requires_grad_(False)
    ddp = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[torch.cuda.current_device()], broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )
    for bank in banks:
        params = (bank.gate_up_proj, bank.down_proj)
        bank._bf16_views = tuple(p.detach().bfloat16().requires_grad_() for p in params)
        for p, view in zip(params, bank._bf16_views):
            p._expert_view = view
        bank.register_load_state_dict_post_hook(_refresh_expert_views)
    return ddp


def build_optimizer(model: torch.nn.Module, args: argparse.Namespace, *,
                    tokens_per_step: int):
    """muP groups: Muon on 2-D body at base lr (width-invariant); AdamW on
    embedding + gains at base lr and on lm_head at lr * base/width.
    tokens_per_step (positions per rank x ranks) sets AdamW's beta2 unless
    --adamw-beta2 pins it."""
    head_mult = args.mup_base_dim / args.model_dim
    muon_params, adamw_const, adamw_head, adamw_router = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad and not hasattr(param, "_expert_view"):
            continue
        if "lm_head" in name:
            adamw_head.append(param)
        elif name.endswith("mlp.gate.weight"):
            adamw_router.append(param)
        elif param.ndim != 2 or "embed" in name:
            if param.ndim == 3 and ".experts." in name:
                muon_params.append(param)
            else:
                adamw_const.append(param)
        else:
            muon_params.append(param)
    router_lr = args.router_lr if args.router_lr is not None else args.adamw_lr
    beta2 = (args.adamw_beta2 if args.adamw_beta2 is not None
             else scaled_adamw_beta2(tokens_per_step))
    betas = (0.9, beta2)
    optimizer = MuonAdamWHybrid([
        {"params": muon_params, "use_muon": True, "lr": args.muon_lr,
         "momentum": args.muon_momentum, "weight_decay": 0.0,
         "normuon": args.normuon, "normuon_beta2": args.normuon_beta2,
         "shard_muon": getattr(args, "shard_muon", True),
         "polar_express": getattr(args, "polar_express", False)},
        {"params": adamw_const, "use_muon": False, "lr": args.adamw_lr,
         "weight_decay": args.weight_decay, "betas": betas},
        {"params": adamw_head, "use_muon": False, "lr": args.adamw_lr * head_mult,
         "weight_decay": args.weight_decay, "betas": betas},
        {"params": adamw_router, "use_muon": False, "lr": router_lr,
         "weight_decay": 0.0, "betas": betas},
    ])
    return optimizer, {
        "mode": "mup_muon_hybrid",
        "polar_express": getattr(args, "polar_express", False),
        "normuon": args.normuon,
        "normuon_beta2": args.normuon_beta2 if args.normuon else None,
        "adamw_beta2": beta2,
        "adamw_beta2_scaled": args.adamw_beta2 is None,
        "tokens_per_step": tokens_per_step,
        "head_lr_mult": head_mult,
        "router_lr": router_lr,
        "router_param_count": sum(p.numel() for p in adamw_router),
        "muon_param_count": sum(p.numel() for p in muon_params),
        "adamw_param_count": sum(
            p.numel() for p in adamw_const + adamw_head + adamw_router
        ),
    }


@triton.jit
def _local_router_kernel(X, VALID, IDS, SUMS, GP, DX, T, E: tl.constexpr, K: tl.constexpr,
                         B: tl.constexpr, P: tl.constexpr, BK: tl.constexpr, BACKWARD: tl.constexpr):
    """One partial histogram, probability sum and entropy per row tile.
    In backward only the probability sum is differentiable. Recompute
    softmax from logits so we never keep the full fp32 probabilities."""
    pid = tl.program_id(0)
    r = pid * B + tl.arange(0, B)
    j = tl.arange(0, P)
    idx = r[:, None] * E + j[None, :]
    mask = (r[:, None] < T) & (j[None, :] < E)
    valid = tl.load(VALID + r, mask=r < T, other=0).to(tl.int1)
    x = tl.load(X + idx, mask=mask, other=-float("inf")).to(tl.float32)
    x = tl.where((r < T)[:, None], x, 0.0)
    shifted = x - tl.max(x, 1)[:, None]
    s = tl.exp(shifted)
    z = tl.sum(s, 1)
    p = s / z[:, None]
    if BACKWARD:
        g = tl.load(GP + j, mask=j < E, other=0.)
        dp = p * (g[None, :] - tl.sum(p * g[None, :], 1)[:, None])
        tl.store(DX + idx, tl.where(valid[:, None], dp, 0.), mask=mask)
    else:
        p = tl.where(valid[:, None], p, 0.)
        psum = tl.sum(p, 0)
        # H = log(sum(exp(shifted))) - E_p[shifted]. One log per row.
        # Avoid 0 * -inf in padded columns and at zero probability.
        expected = tl.sum(p * tl.where(p > 0, shifted, 0.), 1)
        entropy = tl.sum(tl.where(valid, tl.log(z) - expected, 0.))
        col = tl.arange(0, BK)
        keep = valid[:, None] & (col[None, :] < K)
        ids = tl.load(IDS + r[:, None] * K + col[None, :], mask=keep, other=0).to(tl.int32)
        counts = tl.histogram(tl.reshape(ids, (B * BK,)), P)
        # Masked loads go to bin zero. Remove precisely those votes,
        # including the padded columns for non-power-of-two top_k.
        padding = B * BK - tl.sum(valid.to(tl.int32), 0) * K
        counts -= tl.where(j == 0, padding, 0)
        out = SUMS + pid * (E * 2 + 1)
        tl.store(out + j, counts.to(tl.float32), mask=j < E)
        tl.store(out + E + j, psum, mask=j < E)
        tl.store(out + 2 * E, entropy)


class _LocalRouterStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, valid):
        T, E = x.shape
        K = ids.shape[1]
        P = triton.next_power_of_2(E)
        BK = triton.next_power_of_2(K)
        B = min(256, 8192 // P)
        grid = (triton.cdiv(T, B),)
        out = torch.empty(grid[0], E * 2 + 1, device=x.device, dtype=torch.float32)
        _local_router_kernel[grid](x, valid, ids, out, None, None, T, E, K, B, P, BK, False)
        ctx.save_for_backward(x, valid)
        ctx.cfg = (grid, T, E, K, B, P, BK)
        return out.sum(0)

    @staticmethod
    def backward(ctx, grad):
        x, valid = ctx.saved_tensors
        grid, T, E, K, B, P, BK = ctx.cfg
        dx = torch.empty_like(x)
        _local_router_kernel[grid](x, valid, None, None, grad[E:2 * E].contiguous(), dx,
                                   T, E, K, B, P, BK, True)
        return dx, None, None


def global_load_balancing_loss(
    router_logits: tuple[torch.Tensor, ...],
    selected_experts: tuple[torch.Tensor, ...],
    valid_mask: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Qwen3 auxiliary router loss over all sparse layers and DDP ranks.

    The hard top-k counts are global constants.  The local differentiable
    proxy is scaled so DDP's gradient averaging produces the gradient of the
    true global-batch loss.  The straight-through value correction makes every
    rank report the same global scalar, including when one rank is all filler.
    """
    if not router_logits:
        zero = valid_mask.sum(dtype=torch.float32) * 0.0
        return zero, {
            "aux_loss": zero.detach(),
            "assignment_min_frac": zero.detach(),
            "assignment_max_frac": zero.detach(),
            "assignment_cv": zero.detach(),
            "router_entropy": zero.detach(),
            "unused_experts": zero.detach(),
        }
    if len(router_logits) != len(selected_experts):
        raise ValueError("router logits and selected-expert layers do not match")

    mask = valid_mask.to(dtype=torch.float32)
    soft_sums = torch.zeros(num_experts, device=valid_mask.device, dtype=torch.float32)
    hard_counts = torch.zeros_like(soft_sums)
    entropy_sum = torch.zeros((), device=valid_mask.device, dtype=torch.float32)
    valid_rows = mask.sum() * len(router_logits)

    for logits, indices in zip(router_logits, selected_experts):
        if logits.shape[:-1] != valid_mask.shape or logits.shape[-1] != num_experts:
            raise ValueError("router-logit shape does not match the token mask/config")
        if indices.shape != (*valid_mask.shape, top_k):
            raise ValueError("selected-expert shape does not match the token mask/config")
        if (logits.is_cuda and triton is not None and hasattr(tl, "histogram")
                and logits.ndim == 2 and logits.numel() and 8 <= num_experts <= 512
                and 1 <= top_k <= 32 and valid_mask.dtype == torch.bool
                and logits.is_contiguous() and indices.is_contiguous() and valid_mask.is_contiguous()):
            values = _LocalRouterStats.apply(logits, indices, valid_mask)
            hard_counts = hard_counts + values[:num_experts].detach()
            soft_sums = soft_sums + values[num_experts:2 * num_experts]
            entropy_sum = entropy_sum + values[-1].detach()
            continue
        probs = F.softmax(logits, dtype=torch.float32, dim=-1)
        soft_sums = soft_sums + (probs * mask.unsqueeze(-1)).sum(dim=0)
        count_weights = mask.unsqueeze(-1).expand(-1, top_k).reshape(-1)
        hard_counts = hard_counts + torch.bincount(
            indices.reshape(-1), weights=count_weights, minlength=num_experts
        )
        with torch.no_grad():
            detached_probs = probs.detach()
            entropy_sum = entropy_sum - (
                detached_probs
                * detached_probs.clamp_min(torch.finfo(detached_probs.dtype).tiny).log()
                * mask.unsqueeze(-1)
            ).sum()

    distributed = dist.is_available() and dist.is_initialized()
    world_size = dist.get_world_size() if distributed else 1
    # One packed all-reduce instead of four latency-bound ones per step.
    packed = torch.cat([
        hard_counts.detach(),
        soft_sums.detach(),
        entropy_sum.detach().reshape(1),
        valid_rows.detach().reshape(1),
    ])
    if distributed:
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    global_counts = packed[:num_experts]
    global_soft_sums = packed[num_experts:2 * num_experts]
    global_entropy_sum = packed[2 * num_experts]
    global_valid_rows = packed[2 * num_experts + 1]

    safe_global_rows = global_valid_rows.clamp_min(1.0)
    has_valid_rows = (global_valid_rows > 0).to(dtype=torch.float32)
    assignments_per_row = global_counts / safe_global_rows
    global_mean_probs = global_soft_sums / safe_global_rows
    global_aux = (
        has_valid_rows
        * num_experts
        * torch.dot(assignments_per_row, global_mean_probs)
    )
    local_proxy = (
        has_valid_rows
        * world_size
        * num_experts
        / safe_global_rows
        * torch.dot(assignments_per_row, soft_sums)
    )
    aux_loss = local_proxy + (global_aux - local_proxy.detach())

    assignment_frac = global_counts / (safe_global_rows * top_k)
    assignment_mean = assignment_frac.mean()
    stats = {
        "aux_loss": global_aux,
        "assignment_min_frac": assignment_frac.min(),
        "assignment_max_frac": assignment_frac.max(),
        "assignment_cv": assignment_frac.std(unbiased=False)
        / assignment_mean.clamp_min(1e-12),
        "router_entropy": global_entropy_sum / safe_global_rows,
        "unused_experts": (global_counts == 0).sum(dtype=torch.float32),
    }
    return aux_loss, stats


# --------------------------------------------------------------------------- #
# Data: compact byte stream -> per-doc pair streams -> fixed-shape batches
# --------------------------------------------------------------------------- #
def load_compact_tokenized(path: Path, *, target_tokens: int | None,
                           flush_tokens: int = 200_000_000):
    """Stream a jsonl corpus ({"text": ...} per line) into one flat int16
    token buffer + per-doc offsets (~2 bytes/token; 10B+ corpora fit RAM).
    Selection is by cumulative loss-token budget in file order."""
    chunks: list[np.ndarray] = []
    buf: list[int] = []
    offsets: list[int] = [0]
    running = 0
    loss_tokens = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            encoded = json.loads(line)["text"].encode("utf-8")
            buf.append(BOS)
            buf.extend(encoded)
            buf.append(EOS)
            n = len(encoded) + 2
            running += n
            offsets.append(running)
            loss_tokens += n - 1
            if len(buf) >= flush_tokens:
                chunks.append(np.asarray(buf, dtype=np.int16))
                buf = []
            if target_tokens is not None and loss_tokens >= target_tokens:
                break
    if buf:
        chunks.append(np.asarray(buf, dtype=np.int16))
    flat = np.concatenate(chunks) if len(chunks) > 1 else (
        chunks[0] if chunks else np.zeros(0, dtype=np.int16))
    return flat, offsets, loss_tokens, len(offsets) - 1


def load_documents(path: Path, *, target_tokens: int | None):
    """(selected documents, cache digest, tokenizer). Documents are taken in file
    order by loss-token budget. A tokenize_data.py cache directory is memory-
    mapped; a jsonl file is byte-encoded into RAM (digest None). tokenizer is
    {"spec": vocab/special ids, "file": tokenizer.json path or None (bytes)}."""
    if is_document_cache(path):
        docs, manifest = load_document_cache(path)
        spec = manifest["tokenizer"]
        tok_file = None if spec["type"] == BYTE_TOKENIZER["type"] else Path(path) / TOKENIZER_FILE
        if spec["type"] == BYTE_TOKENIZER["type"] and spec != BYTE_TOKENIZER:
            raise ValueError(f"{path}: byte tokenizer {spec} differs from {BYTE_TOKENIZER}")
        return docs.select(target_tokens), manifest_digest(manifest), {"spec": spec, "file": tok_file}
    flat, offsets, _, _ = load_compact_tokenized(path, target_tokens=target_tokens)
    offsets = np.asarray(offsets, dtype=np.int64)
    docs = DocumentTokens([flat], [offsets], [np.diff(offsets) - 2])  # bytes = tokens - BOS/EOS
    return docs, None, {"spec": BYTE_TOKENIZER, "file": None}


@dataclass(frozen=True)
class PackedBatch:
    """A consecutive, whole-document span placed in one static batch."""

    start_doc: int
    end_doc: int
    real_tokens: int


def build_whole_document_batches(bounds: np.ndarray, window: int) -> list[PackedBatch]:
    """Sequential next-fit packing without ever splitting a document.

    The returned batches describe only real pair-stream tokens. Materialization
    adds ignored PAD filler to reach ``window``. Keeping the plan as document
    spans avoids materializing a second, padded copy of a multi-billion-token
    corpus in host memory.
    """
    bounds = np.asarray(bounds, dtype=np.int64)
    if window <= 0:
        raise ValueError("window must be positive")
    if bounds.ndim != 1 or bounds.size < 2 or bounds[0] != 0:
        raise ValueError("bounds must be a 1-D cumulative array starting at zero")
    lengths = np.diff(bounds)
    if np.any(lengths <= 0):
        raise ValueError("every document must contribute at least one loss token")
    longest = int(lengths.max())
    if longest > window:
        doc = int(np.argmax(lengths))
        raise ValueError(
            f"document {doc} has {longest} loss tokens, exceeding "
            f"--tokens-per-batch ({window}); whole-document packing will not split it"
        )

    batches: list[PackedBatch] = []
    start_doc = 0
    used = 0
    for doc, length_np in enumerate(lengths):
        length = int(length_np)
        if used and used + length > window:
            batches.append(PackedBatch(start_doc, doc, used))
            start_doc = doc
            used = 0
        used += length
    if used:
        batches.append(PackedBatch(start_doc, len(lengths), used))
    return batches


def packed_batch_metadata(bounds: np.ndarray, batch: PackedBatch, window: int,
                          max_segment_length: int):
    """Build fixed-shape cu_seqlens and RoPE positions for a packed batch.

    Filler is split into one or more isolated segments so its positions and
    flash-attn ``max_seqlen`` never exceed the real-data model limit. Its loss
    is ignored, and separating it from the final document prevents PAD tokens
    from changing any real-token activation.
    """
    if max_segment_length <= 0:
        raise ValueError("max_segment_length must be positive")
    local = np.asarray(
        bounds[batch.start_doc : batch.end_doc + 1], dtype=np.int64
    ) - int(bounds[batch.start_doc])
    if int(local[-1]) != batch.real_tokens or batch.real_tokens > window:
        raise ValueError("packed batch plan does not match document bounds")
    cu_list = local.tolist()
    remaining = window - batch.real_tokens
    while remaining:
        chunk = min(remaining, max_segment_length)
        cu_list.append(cu_list[-1] + chunk)
        remaining -= chunk
    cu = np.asarray(cu_list, dtype=np.int32)
    seg_lens = np.diff(cu)
    pos = np.arange(window, dtype=np.int64) - np.repeat(cu[:-1].astype(np.int64), seg_lens)
    return cu, pos


def materialize_packed_batch(docs: DocumentTokens, batch: PackedBatch, window: int,
                             max_segment_length: int, pad: int = PAD):
    """Return static-shape arrays; only the prefix contains loss-bearing data.
    The batch's documents are read from docs (RAM or memory-mapped shards)."""
    bounds = docs.pair_bounds
    lo = int(bounds[batch.start_doc])
    hi = int(bounds[batch.end_doc])
    if hi - lo != batch.real_tokens:
        raise ValueError("packed batch token count does not match source span")
    inputs, targets = docs.pairs(batch.start_doc, batch.end_doc)
    ids = np.full(window, pad, dtype=np.int64)
    tgt = np.full(window, LOSS_IGNORE_INDEX, dtype=np.int64)
    ids[:batch.real_tokens] = inputs
    tgt[:batch.real_tokens] = targets
    cu, pos = packed_batch_metadata(
        bounds, batch, window, max_segment_length
    )
    return ids, tgt, pos, cu


def cosine_with_warmup(step, *, warmup_steps, total_steps, min_lr_ratio):
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def resolve_training_schedule(
    actual_steps: int,
    *,
    lr_schedule_steps: int | None,
    warmup_frac: float,
    val_interval_frac: float,
    val_interval_steps: int | None,
) -> tuple[int, int, int]:
    """Resolve LR horizon and validation cadence for this finite data prefix.

    Ordinarily the LR horizon equals the number of actual optimizer steps.  A
    longer explicit horizon makes a short run an exact prefix of that longer
    schedule, including its warmup.  This is useful for extrapolation studies
    without loading or training on the complete data stream.
    """
    if actual_steps <= 0:
        raise ValueError("actual training steps must be positive")
    schedule_steps = actual_steps if lr_schedule_steps is None else lr_schedule_steps
    if schedule_steps < actual_steps:
        raise ValueError("--lr-schedule-steps must be at least the actual training steps")
    if warmup_frac < 0:
        raise ValueError("--warmup-frac must be non-negative")
    warmup_steps = max(10, math.ceil(warmup_frac * schedule_steps))
    if val_interval_steps is not None:
        if val_interval_steps <= 0:
            raise ValueError("--val-interval-steps must be positive")
        resolved_val_interval = val_interval_steps
    else:
        if val_interval_frac <= 0:
            raise ValueError("--val-interval-frac must be positive")
        resolved_val_interval = max(1, math.ceil(val_interval_frac * actual_steps))
    return schedule_steps, warmup_steps, resolved_val_interval


def resolve_run_steps(available_steps: int, max_train_steps: int | None) -> int:
    """Limit execution without changing the shuffled data schedule itself."""
    if available_steps <= 0:
        raise ValueError("available training steps must be positive")
    if max_train_steps is None:
        return available_steps
    if max_train_steps <= 0:
        raise ValueError("--max-train-steps must be positive")
    if max_train_steps > available_steps:
        raise ValueError("--max-train-steps exceeds the available training steps")
    return max_train_steps


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
def finish_wandb_with_timeout(wandb_run, timeout_seconds: float) -> bool:
    """Finish W&B without allowing its helper process to wedge the trainer.

    W&B finalization can wait indefinitely for wandb-core even after the core
    reports that all files were uploaded.  Run it on a daemon thread so the
    successful training process retains control of its own shutdown.
    """
    done = threading.Event()
    errors: list[BaseException] = []

    def finish() -> None:
        try:
            wandb_run.finish()
        except BaseException as exc:  # report after the thread hands control back
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=finish, name="wandb-finish", daemon=True)
    thread.start()
    if not done.wait(timeout_seconds):
        print(json.dumps({"event": "wandb_finish_timeout",
                          "timeout_seconds": timeout_seconds}),
              file=sys.__stderr__, flush=True)
        return False
    if errors:
        print(json.dumps({"event": "wandb_finish_error",
                          "error": repr(errors[0])}),
              file=sys.__stderr__, flush=True)
        return False
    return True


def wandb_train_metrics(record: dict) -> dict:
    """Build one comparable W&B history row for a training step.

    ``train/loss`` is always the unregularized language-model cross entropy.
    For MoE runs, ``train/aux_loss`` exposes the raw expert-balancing loss; the
    same value is also available under the router-namespaced
    ``router/aux_loss`` key.
    """
    metrics = {
        "train/loss": record["loss"],
        "train/tokens_per_sec": record["real_tokens_per_second"],
        "train/compute_tokens_per_sec": record["window_tokens_per_second"],
        "train/packing_utilization": record["observed_packing_utilization"],
        "train/lr": record["lr"],
        "train/peak_cuda_memory_gb": record["peak_cuda_memory_gb"],
        "train/step": record["step"],
        "train/tokens": record["global_total_tokens"],
    }
    if "router_aux_loss" in record:
        metrics.update({
            "train/aux_loss": record["router_aux_loss"],
            "router/aux_loss": record["router_aux_loss"],
            "router/assignment_min_frac": record["router_assignment_min_frac"],
            "router/assignment_max_frac": record["router_assignment_max_frac"],
            "router/assignment_cv": record["router_assignment_cv"],
            "router/entropy": record["router_entropy"],
            "router/unused_experts": record["router_unused_experts"],
        })
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="sparkgpt: DDP muP byte-level packed pretrainer.")
    p.add_argument("--train-path", default="lang_data/fineweb_1b.jsonl")
    p.add_argument("--run-name", default="sparkgpt")
    p.add_argument("--target-tokens", type=int, default=1_000_000_000,
                   help="loss-token budget (global, before rank sharding); default = 1B, "
                        "i.e. Chinchilla-optimal for the default 50M model")
    p.add_argument(
        "--max-train-steps", type=int, default=None,
        help="stop after this many optimizer steps while retaining the data schedule "
             "built from --target-tokens (default: execute the complete schedule)",
    )
    # model (defaults = 50M; see docstring for the 0.6B flag set)
    p.add_argument("--model-layers", type=int, default=16)
    p.add_argument("--model-dim", type=int, default=512)
    p.add_argument("--attention-heads", type=int, default=4)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--intermediate-size", type=int, default=1536)
    p.add_argument("--rope-theta", type=float, default=1_000_000.0)
    p.add_argument("--max-position-embeddings", type=int, default=4096)
    # optional Qwen3-MoE feed-forward layers (--num-experts 0 keeps dense mode)
    p.add_argument("--num-experts", type=int, default=0)
    p.add_argument("--num-experts-per-tok", type=int, default=2)
    p.add_argument("--moe-intermediate-size", type=int, default=768)
    p.add_argument("--decoder-sparse-step", type=int, default=1)
    p.add_argument(
        "--mlp-only-layers", default="",
        help="comma-separated zero-based layer indices that remain dense",
    )
    p.add_argument(
        "--norm-topk-prob", action=argparse.BooleanOptionalAction, default=True,
        help="renormalize the selected expert probabilities (Qwen3 checkpoints: true)",
    )
    p.add_argument("--router-aux-loss-coef", type=float, default=1e-3)
    p.add_argument("--router-init-std", type=float, default=0.02)
    # muP (base hparams defined at --mup-base-dim; verified transfer to 1024)
    p.add_argument("--mup-base-dim", type=int, default=256)
    p.add_argument("--mup-emb-std", type=float, default=0.02)
    p.add_argument("--mup-hidden-std", type=float, default=0.02)
    # optimization (4e-3 verified optimal across widths, 2026-07-01)
    p.add_argument("--muon-lr", type=float, default=4e-3)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument(
        "--polar-express", action=argparse.BooleanOptionalAction, default=False,
        help="use Polar Express (arXiv:2505.16932) per-step minimax coefficients "
             "in Muon's 5-step orthogonalization instead of fixed NS5",
    )
    p.add_argument(
        "--shard-muon", action=argparse.BooleanOptionalAction, default=True,
        help="shard Muon/NorMuon momentum and Newton-Schulz across DDP ranks and "
             "exchange bf16 orthogonalized updates (bit-identical to replicated Muon)",
    )
    p.add_argument(
        "--normuon", action=argparse.BooleanOptionalAction, default=False,
        help="NorMuon (arXiv:2510.05491): scale every row of the orthogonalized "
             "Muon update by the inverse running RMS of that row's updates, then "
             "restore the matrix's norm (same step size, evened out across "
             "neurons)",
    )
    p.add_argument("--normuon-beta2", type=float, default=0.95,
                   help="decay of NorMuon's per-row running mean square")
    p.add_argument("--adamw-lr", type=float, default=5e-4)
    p.add_argument(
        "--adamw-beta2", type=float, default=None,
        help="AdamW second-moment decay. Default: scaled to the tokens per "
             "optimizer step (--tokens-per-batch x ranks) so that its half-life "
             "in tokens matches 0.99 at 98,304 tokens per step, i.e. "
             "0.99 ** (tokens_per_step / 98304). Pass a value to pin it",
    )
    p.add_argument(
        "--router-lr", type=float, default=None,
        help="router AdamW learning rate (default: --adamw-lr; no weight decay)",
    )
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW groups only")
    p.add_argument("--warmup-frac", type=float, default=0.02)
    p.add_argument("--lr-decay-factor", type=float, default=0.1)
    p.add_argument(
        "--lr-schedule-steps", type=int, default=None,
        help="LR schedule horizon in optimizer steps (default: actual training steps); "
             "set longer than the run to train an exact prefix of that schedule",
    )
    # batching / runtime
    p.add_argument("--tokens-per-batch", type=int, default=49152,
                   help="window size per rank per step (GB10 memory optimum)")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--autotune-gemm", action=argparse.BooleanOptionalAction, default=True,
                   help="benchmark inductor Triton GEMM templates against cuBLAS per "
                        "shape (see enable_triton_gemm_autotune); +4.3%% dense on GB10")
    p.add_argument("--fused-swiglu", action=argparse.BooleanOptionalAction, default=True,
                   help="Triton grouped GEMM with the SwiGLU fused into its epilogue for "
                        "the dense MLP and the MoE experts (see _FusedSwiGLU)")
    p.add_argument("--fp8-mlp", action=argparse.BooleanOptionalAction, default=False,
                   help="dense MLP sub-blocks and MoE experts store activations and "
                        "activation grads in fp8 with fp8 GEMMs while training (delayed "
                        "per-tensor scaling; see _FP8MLPBlock / _FP8Experts). Changes "
                        "numerics; validation stays bf16")
    p.add_argument("--triton-attention", action=argparse.BooleanOptionalAction, default=True,
                   help="Triton varlen causal GQA attention (deterministic, native-GQA "
                        "backward, no dQ accumulator) on the fused q/k norm + RoPE path; "
                        "--no-triton-attention uses flash-attn varlen")
    p.add_argument("--fused-norm-qkv", action=argparse.BooleanOptionalAction, default=True,
                   help="fold each attention block's input RMSNorm into its qkv GEMM and "
                        "the norm backward + residual-grad add into the qkv dgrad (needs "
                        "--triton-attention; see _NormQKVAttention)")
    p.add_argument("--fused-ce", action=argparse.BooleanOptionalAction, default=True,
                   help="fused LM head + cross-entropy, chunked over tokens: the (tokens, "
                        "vocab) logits are never materialized (see _LinearCrossEntropy)")
    p.add_argument("--fused-norm-mlp", action=argparse.BooleanOptionalAction, default=True,
                   help="fold each dense MLP's RMSNorm into its fused SwiGLU GEMM "
                        "(needs --fused-swiglu; see _NormSwiGLU)")
    p.add_argument("--fused-qk-rope", action=argparse.BooleanOptionalAction, default=True,
                   help="one Triton pass each way for q/k RMSNorm + RoPE around "
                        "flash-attn (see _QKNormRoPEAttention)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=None, help="default: --seed")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ddp-timeout-seconds", type=int, default=300,
                   help="maximum wait for any DDP collective, including teardown")
    # validation (off unless --val-path is set; lang_data ships
    # fineweb_10m_val_fixed_seed0.jsonl for exactly this)
    p.add_argument("--val-path", default="",
                   help="held-out JSONL or cache, read by rank 0. Evaluate every --val-interval-frac "
                        "of training and at the end")
    p.add_argument("--val-tokens", type=int, default=2_000_000,
                   help="loss-token budget for the val set (packed like training)")
    p.add_argument("--val-interval-frac", type=float, default=0.05)
    p.add_argument(
        "--val-interval-steps", type=int, default=None,
        help="exact validation cadence in optimizer steps; overrides "
             "--val-interval-frac",
    )
    p.add_argument("--save-final", action="store_true")
    p.add_argument("--save-every", type=int, default=0,
                   help="write a RESUMABLE checkpoint (model+optimizer+scheduler+step) "
                        "every N steps; every rank saves to its own local disk (0 = off)")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False,
                   help="resume from the latest ckpt_step*.pt in checkpoints/<run-name>/ "
                        "(same command line; data/sharding must match the fingerprint)")
    # wandb
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--wandb-project", default="sparkgpt")
    p.add_argument("--wandb-entity", default="")
    p.add_argument("--wandb-run-name", default="")
    p.add_argument("--wandb-tags", default="")
    p.add_argument("--wandb-finish-timeout-seconds", type=float, default=30.0,
                   help="maximum wait for wandb-core after training has completed")
    return p.parse_args()


def _stage_validation(val_windows, val_bytes, device, rank, world_size, window):
    """Shard whole validation windows once. Only rank 0 needs the data file.

    Each rank keeps only its own windows resident. Send the exact input arrays
    including padding and document boundaries, with no retokenization.
    """
    count = len(val_windows)
    total = sum(w[-1] for w in val_windows)
    if world_size > 1:
        meta = torch.tensor([count, total, val_bytes], dtype=torch.long, device=device)
        dist.broadcast(meta, src=0)
        count, total, val_bytes = meta.tolist()
        if not count:
            return [], 0, 0, 0
        if rank == 0:
            lengths = torch.tensor([len(w[3]) for w in val_windows],
                                   dtype=torch.long, device=device)
        else:
            lengths = torch.empty(count, dtype=torch.long, device=device)
        dist.broadcast(lengths, src=0)
        cu_sizes = lengths.tolist()

    local = []
    for i in range(count):
        owner = i % world_size
        if rank == 0:
            ids, tgt, pos, cu, _ = val_windows[i]
            if owner != 0:
                data = torch.from_numpy(np.concatenate((ids, tgt, pos, cu))).to(device)
                dist.send(data, dst=owner)
                continue
            inputs = tuple(torch.from_numpy(t).to(device) for t in (ids, tgt, pos, cu))
        elif rank == owner:
            data = torch.empty(3 * window + cu_sizes[i], dtype=torch.long, device=device)
            dist.recv(data, src=0)
            ids, tgt, pos, cu = data.split([window, window, window, cu_sizes[i]])
            inputs = (ids, tgt, pos, cu.int())
        else:
            continue
        local.append((i, inputs))
    return local, count, total, val_bytes


def main() -> None:
    args = parse_args()
    if args.attention_heads % args.kv_heads != 0:
        raise ValueError("--attention-heads must be divisible by --kv-heads")
    if not 0.0 <= args.normuon_beta2 < 1.0:
        raise ValueError("--normuon-beta2 must be in [0, 1)")
    if args.adamw_beta2 is not None and not 0.0 <= args.adamw_beta2 < 1.0:
        raise ValueError("--adamw-beta2 must be in [0, 1)")
    if args.ddp_timeout_seconds <= 0:
        raise ValueError("--ddp-timeout-seconds must be positive")
    if args.wandb_finish_timeout_seconds <= 0:
        raise ValueError("--wandb-finish-timeout-seconds must be positive")
    try:
        mlp_only_layers = tuple(
            int(item) for item in args.mlp_only_layers.split(",") if item.strip()
        )
    except ValueError as exc:
        raise ValueError("--mlp-only-layers must be comma-separated integers") from exc
    if len(set(mlp_only_layers)) != len(mlp_only_layers):
        raise ValueError("--mlp-only-layers contains duplicate indices")
    if any(layer < 0 or layer >= args.model_layers for layer in mlp_only_layers):
        raise ValueError("--mlp-only-layers indices must refer to existing layers")
    if args.num_experts < 0:
        raise ValueError("--num-experts must be nonnegative")
    if args.num_experts > 0:
        if not 1 <= args.num_experts_per_tok <= args.num_experts:
            raise ValueError("--num-experts-per-tok must be between 1 and --num-experts")
        if args.moe_intermediate_size <= 0:
            raise ValueError("--moe-intermediate-size must be positive")
        if args.decoder_sparse_step <= 0:
            raise ValueError("--decoder-sparse-step must be positive")
        if args.router_aux_loss_coef < 0:
            raise ValueError("--router-aux-loss-coef must be nonnegative")
        if args.router_init_std <= 0:
            raise ValueError("--router-init-std must be positive")
        sparse_layers = [
            layer for layer in range(args.model_layers)
            if layer not in mlp_only_layers
            and (layer + 1) % args.decoder_sparse_step == 0
        ]
        if not sparse_layers:
            raise ValueError("MoE is enabled but the layer selection produces no sparse layers")
    elif mlp_only_layers:
        raise ValueError("--mlp-only-layers requires --num-experts > 0")
    data_seed = args.data_seed if args.data_seed is not None else args.seed
    global FUSED_SWIGLU, FUSED_QK_ROPE, FP8_MLP, TRITON_ATTENTION, FUSED_NORM_QKV, FUSED_NORM_MLP
    global FUSED_CE
    FUSED_SWIGLU = args.fused_swiglu
    FUSED_CE = args.fused_ce
    FUSED_NORM_MLP = args.fused_norm_mlp
    FUSED_NORM_QKV = args.fused_norm_qkv
    FUSED_QK_ROPE = args.fused_qk_rope
    FP8_MLP = args.fp8_mlp
    TRITON_ATTENTION = args.triton_attention

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    is_main = rank == 0
    if not torch.cuda.is_available():
        raise RuntimeError("sparkgpt requires CUDA (flash_attn varlen)")
    if distributed:
        torch.cuda.set_device(0)  # one GPU per Spark node
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda:0"),
            timeout=timedelta(seconds=args.ddp_timeout_seconds),
        )
    device = torch.device("cuda")

    torch.manual_seed(args.seed)  # same seed on every rank -> identical init
    random.seed(data_seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- data ----
    data_start = time.perf_counter()
    train_docs, train_cache, tokenizer = load_documents(
        Path(args.train_path), target_tokens=args.target_tokens
    )
    tok_spec = tokenizer["spec"]
    selected_tokens, num_docs = train_docs.num_pairs, train_docs.num_docs
    bounds = train_docs.pair_bounds
    if distributed:
        # every rank reads its own local copy of the data: all must hold the same
        # documents, and all must stop if not (not just the odd one out)
        identities = [None] * world_size
        dist.all_gather_object(identities, (train_cache, selected_tokens, num_docs))
        if len(set(identities)) != 1:
            raise ValueError(f"rank {rank}: ranks loaded different training data "
                             f"(cache digest, loss tokens, docs per rank): {identities}")
    window = args.tokens_per_batch
    max_doc_pairs = int(np.diff(bounds).max())
    train_batches = build_whole_document_batches(bounds, window)
    global_max_seqlen = max_doc_pairs  # CONSTANT (compile trap)
    if global_max_seqlen > args.max_position_embeddings:
        raise ValueError(f"longest packed segment ({global_max_seqlen}) exceeds "
                         f"--max-position-embeddings ({args.max_position_embeddings})")
    global_batch_order = list(range(len(train_batches)))
    random.Random(data_seed + 1).shuffle(global_batch_order)
    # Pad the global schedule, rather than dropping a real batch, so every rank
    # executes the same number of DDP steps and every selected document trains.
    # A -1 slot materializes as an all-PAD, zero-real-token batch; at least one
    # other rank has real tokens in that final step.
    ddp_filler_batches = (-len(global_batch_order)) % world_size
    global_batch_order.extend([-1] * ddp_filler_batches)
    scheduled_batches = len(global_batch_order)
    window_order = global_batch_order[rank::world_size]
    available_steps = len(window_order)
    steps_total = resolve_run_steps(available_steps, args.max_train_steps)
    window_order = window_order[:steps_total]
    executed_global_order = global_batch_order[:steps_total * world_size]
    training_real_tokens = sum(
        train_batches[w].real_tokens for w in executed_global_order if w >= 0
    )
    # Every rank knows the whole schedule, so the global real-token count of
    # each DDP step is a host-side constant: no per-step all_reduce, and no
    # device sync before the optimizer can be launched.
    step_global_tokens = [
        sum(train_batches[w].real_tokens
            for w in global_batch_order[i * world_size:(i + 1) * world_size]
            if w >= 0)
        for i in range(steps_total)
    ]
    training_compute_tokens = steps_total * world_size * window
    packing_utilization = training_real_tokens / training_compute_tokens
    lr_schedule_steps, warmup_steps, val_interval = resolve_training_schedule(
        steps_total,
        lr_schedule_steps=args.lr_schedule_steps,
        warmup_frac=args.warmup_frac,
        val_interval_frac=args.val_interval_frac,
        val_interval_steps=args.val_interval_steps,
    )

    # Load held-out validation data on rank 0: whole-document packed in file order
    # so the metric is stable across runs.
    val_windows: list = []
    val_bytes = 0
    if args.val_path and is_main:
        vdocs, _, vtokenizer = load_documents(Path(args.val_path), target_tokens=args.val_tokens)
        if vtokenizer["spec"] != tok_spec:
            raise ValueError(f"--val-path tokenizer {vtokenizer['spec']} differs from "
                             f"--train-path's {tok_spec}")
        val_bytes = vdocs.num_bytes
        vbounds = vdocs.pair_bounds
        val_batches = build_whole_document_batches(vbounds, window)
        val_max_seg = int(np.diff(vbounds).max())
        if val_max_seg > args.max_position_embeddings:
            raise ValueError("longest val segment exceeds --max-position-embeddings")
        global_max_seqlen = max(global_max_seqlen, val_max_seg)
        for val_batch in val_batches:
            ids, tgt, pos, cu = materialize_packed_batch(
                vdocs, val_batch, window, global_max_seqlen, pad=tok_spec["pad"]
            )
            val_windows.append((ids, tgt, pos, cu, val_batch.real_tokens))
    if distributed:
        # Rank 0 may have widened this for validation. Keep the Python constant
        # identical on every rank so training compiles the same graph/kernel.
        max_seqlen_t = torch.tensor(global_max_seqlen, device=device, dtype=torch.int64)
        dist.broadcast(max_seqlen_t, src=0)
        global_max_seqlen = int(max_seqlen_t.item())
    data_elapsed = time.perf_counter() - data_start

    # ---- model / muP / DDP / compile ----
    config = ModelConfig(
        vocab_size=tok_spec["vocab_size"],
        hidden_size=args.model_dim,
        num_hidden_layers=args.model_layers,
        intermediate_size=args.intermediate_size,
        num_attention_heads=args.attention_heads,
        num_key_value_heads=args.kv_heads,
        head_dim=args.head_dim,
        max_position_embeddings=args.max_position_embeddings,
        rope_theta=args.rope_theta,
        num_experts=args.num_experts,
        num_experts_per_tok=args.num_experts_per_tok,
        moe_intermediate_size=args.moe_intermediate_size,
        decoder_sparse_step=args.decoder_sparse_step,
        mlp_only_layers=mlp_only_layers,
        norm_topk_prob=args.norm_topk_prob,
        router_aux_loss_coef=args.router_aux_loss_coef,
    )
    model = ByteLM(config).to(device)
    mup_summary = apply_mup_init(model, base_dim=args.mup_base_dim,
                                 emb_std=args.mup_emb_std, hidden_std=args.mup_hidden_std,
                                 router_std=args.router_init_std)
    raw_model = model  # for checkpointing
    if distributed:
        # RoPE caches are immutable and deterministically identical on every
        # rank, so broadcasting them before every forward is unnecessary.
        # gradient_as_bucket_view avoids copying all fp32 gradients into DDP
        # buckets every step (saves 202 MB on 50M, 1.76 GB / ~16 ms on 0.6B).
        model = _wrap_ddp(model, shard_muon=args.shard_muon, normuon=args.normuon,
                          momentum=args.muon_momentum)
    if args.compile:
        if args.autotune_gemm:
            enable_triton_gemm_autotune()
        model = torch.compile(model, mode="default", dynamic=False)
    optimizer, optimizer_summary = build_optimizer(
        model, args, tokens_per_step=window * world_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_with_warmup(
            step, warmup_steps=warmup_steps, total_steps=lr_schedule_steps,
            min_lr_ratio=args.lr_decay_factor),
    )

    run_dir = Path("checkpoints") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    param_count = sum(p.numel() for p in raw_model.parameters())
    expert_param_count = sum(
        p.numel() for name, p in raw_model.named_parameters() if ".experts." in name
    )
    active_expert_param_count = (
        expert_param_count * args.num_experts_per_tok // args.num_experts
        if args.num_experts > 0 else 0
    )
    active_param_count = param_count - expert_param_count + active_expert_param_count
    config_payload = {
        "args": vars(args),
        "model_config": asdict(config),
        "parameter_count": param_count,
        "active_parameter_count": active_param_count,
        "expert_parameter_count": expert_param_count,
        "mup": mup_summary,
        "optimizer": optimizer_summary,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "selected_docs": num_docs,
        "selected_loss_tokens": selected_tokens,
        "train_cache": train_cache,
        "packing_format": PACKING_FORMAT,
        "window_tokens": window,
        "packed_real_batches": len(train_batches),
        "ddp_filler_batches": ddp_filler_batches,
        "scheduled_batches": scheduled_batches,
        "available_steps_per_rank": available_steps,
        "executed_scheduled_batches": steps_total * world_size,
        "real_tokens_used": training_real_tokens,
        "padding_compute_tokens": training_compute_tokens - training_real_tokens,
        "packing_utilization": packing_utilization,
        "steps_per_rank": steps_total,
        "lr_schedule_steps": lr_schedule_steps,
        "warmup_steps": warmup_steps,
        "val_interval_steps": val_interval,
        "world_size": world_size,
        "rank": rank,
        "data_prep_seconds": data_elapsed,
    }
    if is_main:
        print(json.dumps(config_payload, indent=2), flush=True)
        (run_dir / "config.json").write_text(json.dumps(config_payload, indent=2),
                                             encoding="utf-8")

    wandb_run = None
    if args.wandb and is_main:
        import wandb
        wandb_run = wandb.init(
            project=args.wandb_project, entity=args.wandb_entity or None,
            name=args.wandb_run_name or args.run_name,
            tags=[t for t in args.wandb_tags.split(",") if t],
            config=config_payload,
        )
        wandb.define_metric("train/tokens")
        wandb.define_metric("*", step_metric="train/tokens")

    # Packed active-tile attention wins when the 3-D (cdiv(max_seqlen, 128), n_seq)
    # grid is mostly empty (e.g. BPE-32k: ~84-87% empty); byte-level (~42% empty)
    # keeps the 3-D grid. Decided once from train_batches so every rank compiles one graph.
    if train_batches and TRITON_ATTENTION:
        sample_n = min(len(train_batches), 256)
        seg_lens_all = np.diff(bounds)
        max_blks = (global_max_seqlen + 127) // 128
        old_grid_sum = 0
        act_tile_sum = 0
        for b in train_batches[:sample_n]:
            sl = seg_lens_all[b.start_doc:b.end_doc]
            old_grid_sum += max_blks * len(sl)
            act_tile_sum += int(((sl + 127) // 128).sum())
        use_packed_attn = old_grid_sum > 0 and act_tile_sum < 0.55 * old_grid_sum
    else:
        use_packed_attn = False

    # Double-buffered pinned host buffers avoid pageable H2D syncs between steps.
    _pin_ids = [torch.empty(window, dtype=torch.int64, pin_memory=True) for _ in range(2)]
    _pin_tgt = [torch.empty(window, dtype=torch.int64, pin_memory=True) for _ in range(2)]
    _pin_pos = [torch.empty(window, dtype=torch.int64, pin_memory=True) for _ in range(2)]
    _pin_slot = [0]

    def batch_for(w: int):
        packed = train_batches[w] if w >= 0 else PackedBatch(0, 0, 0)
        ids_np, tgt_np, pos, cu = materialize_packed_batch(
            train_docs, packed, window, global_max_seqlen, pad=tok_spec["pad"]
        )
        s = _pin_slot[0] & 1
        _pin_slot[0] += 1
        _pin_ids[s].copy_(torch.from_numpy(ids_np))
        _pin_tgt[s].copy_(torch.from_numpy(tgt_np))
        _pin_pos[s].copy_(torch.from_numpy(pos))
        ids = _pin_ids[s].to(device, non_blocking=True)
        tgt = _pin_tgt[s].to(device, non_blocking=True)
        pos_t = _pin_pos[s].to(device, non_blocking=True)
        cu_t = torch.from_numpy(cu).pin_memory().to(device, non_blocking=True)
        torch._dynamo.mark_dynamic(cu_t, 0)  # varying segment count (compile trap)
        attn_tiles = None
        if use_packed_attn:
            tseq_np, tblk_np = _build_attention_tiles_np(cu, 128)
            tseq_t = torch.from_numpy(tseq_np).pin_memory().to(device, non_blocking=True)
            tblk_t = torch.from_numpy(tblk_np).pin_memory().to(device, non_blocking=True)
            torch._dynamo.mark_dynamic(tseq_t, 0)
            torch._dynamo.mark_dynamic(tblk_t, 0)
            attn_tiles = (tseq_t, tblk_t)
        return ids, tgt, pos_t, cu_t, packed.real_tokens, attn_tiles

    def forward_backward(w: int, global_tokens: int):
        ids, tgt, pos_t, cu_t, real_tokens, attn_tiles = batch_for(w)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            model_output = model(
                ids,
                pos_t,
                cu_t,
                global_max_seqlen,
                output_router_logits=config.num_experts > 0,
                targets=tgt,
                attn_tiles=attn_tiles,
            )
            if config.num_experts > 0:
                loss_sum, router_logits, selected_experts = model_output
            else:
                loss_sum = model_output
        # Packed batches contain different numbers of real targets. DDP averages
        # gradients across ranks, so compensate by world_size/global_tokens to
        # make the result exactly the global token-mean gradient.
        scaled_loss = loss_sum * (world_size / global_tokens)
        router_stats = None
        if config.num_experts > 0:
            router_aux_loss, router_stats = global_load_balancing_loss(
                router_logits,
                selected_experts,
                tgt != LOSS_IGNORE_INDEX,
                num_experts=config.num_experts,
                top_k=config.num_experts_per_tok,
            )
            scaled_loss = scaled_loss + config.router_aux_loss_coef * router_aux_loss
        scaled_loss.backward()
        return loss_sum.detach(), real_tokens, global_tokens, router_stats

    # Keep data loading local to rank 0. Validation bypasses DDP, so an
    # uneven shard (even an empty one) is safe until the final reduction.
    val_gpu, n_val, val_tokens, val_bytes = _stage_validation(
        val_windows, val_bytes, device, rank, world_size, window)
    val_windows.clear()
    if n_val and is_main:
        print(json.dumps({"event": "val_setup", "val_windows": n_val,
                          "val_interval_steps": val_interval}), flush=True)

    @torch.no_grad()
    def run_val() -> tuple[float, float]:
        """Mean loss per real target and bits per UTF-8 byte, including EOS."""
        raw_model.eval()
        losses = torch.zeros(n_val, device=device, dtype=torch.float32)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i, (ids, tgt, pos, cu) in val_gpu:
                losses[i] = raw_model(ids, pos, cu, global_max_seqlen, targets=tgt)
        raw_model.train()
        # Exactly one contributor per slot. Keep the original summation
        # order and sync once per validation instead of once per window.
        if distributed:
            dist.all_reduce(losses)
        total_loss = sum(losses.tolist())
        return total_loss / max(1, val_tokens), total_loss / math.log(2) / max(1, val_bytes)

    # ---- resume ----
    # The packed-batch schedule is deterministic (data_seed + fingerprint below), so a
    # checkpoint only needs the per-rank step count to rejoin the exact stream.
    # Every rank writes/reads its OWN local copy (no shared fs across Sparks).
    # Model weights are replicated. Sharded Muon velocities belong to this rank.
    fingerprint = {
        "train_path": args.train_path,
        "model_config": asdict(config),
        "selected_tokens": selected_tokens,
        "window": window,
        "packing_format": PACKING_FORMAT,
        "scheduled_batches": scheduled_batches,
        "ddp_filler_batches": ddp_filler_batches,
        "available_steps": available_steps,
        "real_tokens_used": training_real_tokens,
        "data_seed": data_seed,
        "world_size": world_size,
        "steps_total": steps_total,
        "lr_schedule_steps": lr_schedule_steps,
        "warmup_steps": warmup_steps,
        "val_interval_steps": val_interval,
    }
    if train_cache is not None:  # jsonl fingerprints stay as they were (old checkpoints resume)
        fingerprint["train_cache"] = train_cache

    def save_resumable(step: int):
        torch.save({
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "fingerprint": fingerprint,
        }, run_dir / f"ckpt_step{step:07d}.pt")
        if is_main:  # ready-to-load HF twin (model only)
            export_hf(raw_model, run_dir / f"hf_step{step:07d}", tokenizer)

    start_step = 0
    if args.resume:
        ckpts = sorted(run_dir.glob("ckpt_step*.pt"))
        ckpts = [p for p in ckpts if not p.stem.endswith("_unfused")]
        if ckpts:
            ckpt = torch.load(ckpts[-1], map_location="cpu", weights_only=True)
            if ckpt["fingerprint"] != fingerprint:
                raise ValueError(f"resume fingerprint mismatch: ckpt {ckpt['fingerprint']} "
                                 f"vs current {fingerprint}")
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_step = ckpt["step"]
            if is_main:
                print(json.dumps({"event": "resume", "from": str(ckpts[-1]),
                                  "step": start_step}), flush=True)
        elif is_main:
            print(json.dumps({"event": "resume", "from": None, "step": 0}), flush=True)
    if distributed:  # every rank must have found the same step
        agree = torch.tensor([start_step, -start_step], device=device, dtype=torch.float64)
        dist.all_reduce(agree, op=dist.ReduceOp.MIN)
        if int(agree[0].item()) != -int(agree[1].item()):
            raise RuntimeError(f"ranks disagree on resume step (rank {rank}: {start_step})")
    remaining = window_order[start_step:]

    # ---- prewarm (one static shape; both ranks in lockstep) ----
    model.train()
    if remaining:
        prewarm_start = time.perf_counter()
        warm_loss_sum, _, warm_global_tokens, warm_router_stats = forward_backward(
            remaining[0], step_global_tokens[start_step]
        )
        if distributed:
            dist.all_reduce(warm_loss_sum, op=dist.ReduceOp.SUM)
        warm_loss = warm_loss_sum / warm_global_tokens
        optimizer.zero_grad(set_to_none=True)
        if FP8_MLP:  # the prewarm step's amax seeds the first real step's fp8 scales
            fp8_update_scales(raw_model)
        torch.cuda.synchronize()
        if is_main:
            prewarm_record = {
                "event": "prewarm",
                "elapsed_seconds": time.perf_counter() - prewarm_start,
                "warm_loss": float(warm_loss.float().item()),
            }
            if warm_router_stats is not None:
                prewarm_record["router_aux_loss"] = float(
                    warm_router_stats["aux_loss"].item()
                )
            print(json.dumps(prewarm_record), flush=True)

    # ---- train ----
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started_at = time.perf_counter()
    local_total_tokens = sum(
        train_batches[w].real_tokens for w in window_order[:start_step] if w >= 0
    )
    global_total_tokens_t = torch.tensor(
        local_total_tokens, device=device, dtype=torch.int64
    )
    if distributed:
        dist.all_reduce(global_total_tokens_t, op=dist.ReduceOp.SUM)
    global_total_tokens = int(global_total_tokens_t.item())
    global_compute_tokens = start_step * window * world_size
    session_start_global_tokens = global_total_tokens
    session_start_compute_tokens = global_compute_tokens
    last_log_time = started_at
    last_log_global_tokens = global_total_tokens
    last_log_compute_tokens = global_compute_tokens
    last_val_loss = None
    last_router_stats = None
    cumulative_validation_seconds = 0.0
    metrics_file = (run_dir / "metrics.jsonl").open(
        "a" if start_step else "w", encoding="utf-8") if is_main else None

    # The fp8 gradient scales cannot be seeded before a fresh run starts: the LM head is
    # zero, so the prewarm step and step 1 send no gradient into the body. The first step
    # that does would quantize its MLP gradients at the initial unit scale and flush them
    # all to zero, so it runs twice: the first pass only measures, the scales are rolled,
    # and the second pass is the one the optimizer sees. (A resumed run's prewarm does
    # see gradients, so this never triggers there.)
    fp8_seeding = FP8_MLP and fp8_unseeded_gradients(raw_model)[0]

    for step, w in enumerate(remaining, start=start_step + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_sum, local_step_tokens, global_step_tokens, router_stats = forward_backward(
            w, step_global_tokens[step - 1]
        )
        if fp8_seeding:
            flags = torch.tensor(fp8_unseeded_gradients(raw_model), device=device,
                                 dtype=torch.float32)
            if distributed:  # the ranks repeat the step together or not at all
                dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            fp8_seeding, fp8_recorded = (bool(f) for f in flags.tolist())
            if fp8_recorded:
                fp8_update_scales(raw_model)
                optimizer.zero_grad(set_to_none=True)
                loss_sum, local_step_tokens, global_step_tokens, router_stats = forward_backward(
                    w, step_global_tokens[step - 1]
                )
                if is_main:
                    print(json.dumps({"event": "fp8_seed_gradient_scales", "step": step}),
                          flush=True)
        last_router_stats = router_stats
        optimizer.step()
        scheduler.step()
        if FP8_MLP:
            fp8_update_scales(raw_model)
        local_total_tokens += local_step_tokens
        global_total_tokens += global_step_tokens
        global_compute_tokens += window * world_size

        if step == 1 or step % args.log_every == 0 or step == steps_total:
            torch.cuda.synchronize()
            now = time.perf_counter()
            if distributed:  # exact token-weighted loss across ranks
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            loss = loss_sum / global_step_tokens
            if is_main:
                record = {
                    "step": step,
                    "total_steps": steps_total,
                    "loss": float(loss.float().item()),
                    "total_tokens": local_total_tokens,
                    "global_total_tokens": global_total_tokens,
                    "global_compute_tokens": global_compute_tokens,
                    "elapsed_seconds": now - started_at,
                    "training_elapsed_seconds":
                        now - started_at - cumulative_validation_seconds,
                    "window_tokens_per_second":
                        (global_compute_tokens - last_log_compute_tokens)
                        / max(1e-9, now - last_log_time),
                    "real_tokens_per_second":
                        (global_total_tokens - last_log_global_tokens)
                        / max(1e-9, now - last_log_time),
                    "global_tokens_per_second":
                        (global_total_tokens - session_start_global_tokens)
                        / max(1e-9, now - started_at),
                    "observed_packing_utilization":
                        (global_total_tokens - session_start_global_tokens)
                        / max(1, global_compute_tokens - session_start_compute_tokens),
                    "lr": optimizer.param_groups[0]["lr"],
                    "peak_cuda_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
                }
                if router_stats is not None:
                    record.update({
                        "router_aux_loss": float(router_stats["aux_loss"].item()),
                        "router_assignment_min_frac": float(
                            router_stats["assignment_min_frac"].item()
                        ),
                        "router_assignment_max_frac": float(
                            router_stats["assignment_max_frac"].item()
                        ),
                        "router_assignment_cv": float(
                            router_stats["assignment_cv"].item()
                        ),
                        "router_entropy": float(router_stats["router_entropy"].item()),
                        "router_unused_experts": int(
                            router_stats["unused_experts"].item()
                        ),
                    })
                print(json.dumps(record), flush=True)
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
                if wandb_run is not None:
                    # A single call keeps LM and router metrics on the same W&B
                    # history row and therefore on the same token x-axis.
                    wandb_run.log(wandb_train_metrics(record))
            last_log_time = now
            last_log_global_tokens = global_total_tokens
            last_log_compute_tokens = global_compute_tokens

        if n_val and (step % val_interval == 0 or step == steps_total):
            validation_started_at = time.perf_counter()
            v_loss, v_bpb = run_val()
            validation_finished_at = time.perf_counter()
            validation_seconds = validation_finished_at - validation_started_at
            cumulative_validation_seconds += validation_seconds
            last_val_loss, last_val_bpb = v_loss, v_bpb
            elapsed_at_validation = validation_finished_at - started_at
            vrec = {"event": "validation", "step": step, "total_steps": steps_total,
                    "val_loss": v_loss, "val_bpb": v_bpb,
                    "elapsed_seconds": elapsed_at_validation,
                    "training_elapsed_seconds":
                        elapsed_at_validation - cumulative_validation_seconds,
                    "validation_seconds": validation_seconds,
                    "cumulative_validation_seconds": cumulative_validation_seconds}
            if is_main:
                print(json.dumps(vrec), flush=True)
                metrics_file.write(json.dumps(vrec) + "\n")
                metrics_file.flush()
                if wandb_run is not None:
                    wandb_run.log({"val/loss": v_loss, "val/bpb": v_bpb, "train/step": step,
                                   "train/tokens": global_total_tokens})

        if args.save_every and step % args.save_every == 0:
            save_resumable(step)  # every rank, to its own disk
            if is_main:
                print(json.dumps({"event": "ckpt", "step": step}), flush=True)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started_at
    finished = {
        "event": "finished",
        "elapsed_seconds": elapsed,
        "training_elapsed_seconds": elapsed - cumulative_validation_seconds,
        "validation_elapsed_seconds": cumulative_validation_seconds,
        "total_tokens": local_total_tokens,
        "global_total_tokens": global_total_tokens,
        "global_compute_tokens": global_compute_tokens,
        "global_tokens_per_second":
            (global_total_tokens - session_start_global_tokens) / max(1e-9, elapsed),
        "global_compute_tokens_per_second":
            (global_compute_tokens - session_start_compute_tokens) / max(1e-9, elapsed),
        "packing_utilization": packing_utilization,
        "peak_cuda_memory_gb": torch.cuda.max_memory_allocated() / 1024**3,
        "world_size": world_size,
    }
    if last_val_loss is not None:
        finished["final_val_loss"] = last_val_loss
        finished["final_val_bpb"] = last_val_bpb
    if last_router_stats is not None:
        finished.update({
            "final_router_aux_loss": float(last_router_stats["aux_loss"].item()),
            "final_router_assignment_cv": float(
                last_router_stats["assignment_cv"].item()
            ),
            "final_router_entropy": float(last_router_stats["router_entropy"].item()),
            "final_router_unused_experts": int(
                last_router_stats["unused_experts"].item()
            ),
        })

    # Tear DDP down while every rank is at the same point, before rank 0 enters
    # checkpoint export or W&B finalization.  Previously rank 1 waited in this
    # barrier while rank 0 called wandb.finish(); a wedged wandb-core therefore
    # kept both torchrun jobs (and both GPUs) alive forever.
    if distributed:
        print(json.dumps({"event": "ddp_teardown_start", "rank": rank}), flush=True)
        try:
            dist.barrier()
        finally:
            dist.destroy_process_group()
        print(json.dumps({"event": "ddp_teardown_complete", "rank": rank}), flush=True)

    if is_main:
        metrics_file.close()
        if args.save_final:
            torch.save(raw_model.state_dict(), run_dir / "model_final.pt")
            export_hf(raw_model, run_dir / "hf", tokenizer)
        (run_dir / "summary.json").write_text(json.dumps(finished, indent=2), encoding="utf-8")
        print(json.dumps(finished), flush=True)
        if wandb_run is not None:
            wandb_run.log({"final/tokens_per_sec": finished["global_tokens_per_second"],
                           "train/tokens": finished["global_total_tokens"]})
            if not finish_wandb_with_timeout(
                    wandb_run, args.wandb_finish_timeout_seconds):
                # All artifacts are durable and DDP is already gone.  Bypass
                # W&B's atexit hook/non-daemon threads so torchrun sees a clean
                # successful worker exit rather than another indefinite wait.
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)


if __name__ == "__main__":
    main()
