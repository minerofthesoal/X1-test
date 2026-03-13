"""Reusable building blocks: RMSNorm, RoPE, Attention, SwiGLU MLP."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RMS Layer Normalization (no mean-centering, no bias)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich 2019)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x.float()).type_as(x) * self.weight


# ---------------------------------------------------------------------------
# Rotary Position Embeddings (RoPE)
# ---------------------------------------------------------------------------

def precompute_freqs_cis(
    dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Precompute complex-form RoPE frequencies.
    Returns tensor of shape (max_seq_len, dim // 2) as complex64.
    """
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    )
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to query and key tensors.

    Args:
        xq: (batch, seq, n_heads, head_dim)
        xk: (batch, seq, n_kv_heads, head_dim)
        freqs_cis: (seq, head_dim // 2) complex

    Returns:
        Rotated xq and xk of same shape.
    """
    # Reshape to complex: (batch, seq, heads, head_dim/2)
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # freqs_cis: (seq, head_dim/2) → (1, seq, 1, head_dim/2)
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---------------------------------------------------------------------------
# Multi-Head Self-Attention with GQA support and KV-cache
# ---------------------------------------------------------------------------

class X1Attention(nn.Module):
    """
    Multi-head causal self-attention with:
      - Rotary position embeddings (RoPE)
      - Optional Grouped Query Attention (GQA)
      - KV-cache for autoregressive generation
      - Flash Attention 2 when available
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        self.dropout_p = config.attention_dropout

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self._use_flash = False
        try:
            from torch.nn.functional import scaled_dot_product_attention
            self._use_flash = True
        except ImportError:
            pass

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, S, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(B, S, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(B, S, self.num_kv_heads, self.head_dim)

        # Apply RoPE
        q, k = apply_rotary_emb(q, k, freqs_cis)

        # Append to KV cache if provided
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)

        present = (k, v) if use_cache else None
        kv_seq_len = k.shape[1]

        # Expand KV heads for GQA  (B, kv_S, kv_H, D) → (B, kv_S, H, D)
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=2)
            v = v.repeat_interleave(self.groups, dim=2)

        # (B, S, H, D) → (B, H, S, D) for attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self._use_flash:
            # PyTorch >= 2.0 scaled_dot_product_attention (uses FlashAttn if available)
            dropout = self.dropout_p if self.training else 0.0
            if attention_mask is not None:
                # Convert bool mask to float bias
                attn_bias = torch.zeros(B, 1, S, kv_seq_len, device=q.device, dtype=q.dtype)
                attn_bias = attn_bias.masked_fill(~attention_mask, float("-inf"))
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dropout)
            else:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
        else:
            scale = math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) / scale
            # Causal mask
            causal_mask = torch.tril(
                torch.ones(S, kv_seq_len, device=q.device, dtype=torch.bool)
            ).unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(~causal_mask, float("-inf"))
            if attention_mask is not None:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            scores = F.softmax(scores, dim=-1)
            if self.training and self.dropout_p > 0:
                scores = F.dropout(scores, p=self.dropout_p)
            out = torch.matmul(scores, v)

        # (B, H, S, D) → (B, S, H*D)
        out = out.transpose(1, 2).contiguous().view(B, S, -1)
        out = self.o_proj(out)
        return out, present


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward Network
# ---------------------------------------------------------------------------

class X1MLP(nn.Module):
    """
    SwiGLU MLP: FFN(x) = down( SiLU(gate(x)) * up(x) )
    No biases anywhere, matching modern LLaMA-style architectures.
    """

    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj   = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(config.mlp_dropout) if config.mlp_dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x)))


# ---------------------------------------------------------------------------
# Single Transformer Decoder Block
# ---------------------------------------------------------------------------

class X1DecoderLayer(nn.Module):
    """Pre-norm transformer block: RMSNorm → Attn → residual, RMSNorm → MLP → residual."""

    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = X1Attention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = X1MLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cis: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple]]:
        # Self-attention with pre-norm and residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, present = self.self_attn(
            hidden_states,
            freqs_cis=freqs_cis,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # MLP with pre-norm and residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, present
