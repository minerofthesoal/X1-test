"""X1 causal language model."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from safetensors.torch import save_file, load_file

from .config import X1Config
from .layers import RMSNorm, X1DecoderLayer, precompute_freqs_cis


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CausalLMOutput:
    loss: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None


# ---------------------------------------------------------------------------
# Base model (no LM head)
# ---------------------------------------------------------------------------

class X1Model(nn.Module):
    """
    Stack of transformer decoder layers with token embeddings.
    Does NOT include the language-model head.
    """

    def __init__(self, config: X1Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.embed_dropout = nn.Dropout(config.embed_dropout) if config.embed_dropout > 0 else nn.Identity()
        self.layers = nn.ModuleList([X1DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Precompute and register RoPE frequencies
        freqs = precompute_freqs_cis(
            config.head_dim,
            config.max_position_embeddings,
            theta=config.rope_theta,
        )
        self.register_buffer("freqs_cis", freqs, persistent=False)

        self._init_weights()

    def _init_weights(self):
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> Tuple:
        B, S = input_ids.shape

        past_len = 0 if past_key_values is None else past_key_values[0][0].shape[1]
        freqs_cis = self.freqs_cis[past_len : past_len + S]

        hidden_states = self.embed_dropout(self.embed_tokens(input_ids))

        all_hidden_states = (hidden_states,) if output_hidden_states else None
        present_key_values: List[Tuple] = []

        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            hidden_states, present = layer(
                hidden_states,
                freqs_cis=freqs_cis,
                attention_mask=attention_mask,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            if use_cache:
                present_key_values.append(present)
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

        hidden_states = self.norm(hidden_states)

        return (
            hidden_states,
            present_key_values if use_cache else None,
            all_hidden_states,
        )


# ---------------------------------------------------------------------------
# Causal LM head
# ---------------------------------------------------------------------------

class X1ForCausalLM(nn.Module):
    """
    X1 language model for next-token prediction.

    ~91.6M parameters with default config.
    Supports:
      - KV-cache for fast autoregressive generation
      - Weight tying between input embedding and LM head
      - Gradient checkpointing for memory-efficient training
      - save/load via safetensors
    """

    def __init__(self, config: X1Config):
        super().__init__()
        self.config = config
        self.model = X1Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        self._gradient_checkpointing = False

    # ------------------------------------------------------------------
    # Gradient checkpointing
    # ------------------------------------------------------------------

    def gradient_checkpointing_enable(self):
        self._gradient_checkpointing = True
        for layer in self.model.layers:
            layer.__class__._original_forward = layer.__class__.forward

            def make_ckpt_forward(orig_fwd):
                def ckpt_forward(self, hidden_states, freqs_cis, attention_mask=None,
                                 past_key_value=None, use_cache=False):
                    def recompute(*args):
                        return orig_fwd(self, *args, attention_mask=attention_mask,
                                        past_key_value=past_key_value, use_cache=use_cache)
                    return torch.utils.checkpoint.checkpoint(
                        recompute, hidden_states, freqs_cis, use_reentrant=False
                    )
                return ckpt_forward

            layer.forward = make_ckpt_forward(layer.__class__._original_forward).__get__(layer)

    def gradient_checkpointing_disable(self):
        self._gradient_checkpointing = False
        for layer in self.model.layers:
            if hasattr(layer.__class__, '_original_forward'):
                layer.forward = layer.__class__._original_forward.__get__(layer)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple]] = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
    ) -> CausalLMOutput:
        hidden_states, past_kvs, all_hs = self.model(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
        )

        logits = self.lm_head(hidden_states)  # (B, S, vocab_size)

        loss = None
        if labels is not None:
            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=past_kvs,
            hidden_states=all_hs,
        )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def num_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters() if not trainable_only else filter(lambda p: p.requires_grad, self.parameters())
        return sum(p.numel() for p in params)

    def num_parameters_unique(self) -> int:
        """Count unique parameters (respects weight tying)."""
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save_pretrained(self, save_dir: str | Path):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.config.save(save_dir / "config.json")
        # Save weights via safetensors
        state = {k: v.contiguous() for k, v in self.state_dict().items()}
        save_file(state, save_dir / "model.safetensors")
        print(f"Saved X1 model to {save_dir}")

    @classmethod
    def from_pretrained(cls, load_dir: str | Path, device: str = "cpu") -> "X1ForCausalLM":
        load_dir = Path(load_dir)
        config = X1Config.from_json(load_dir / "config.json")
        model = cls(config)
        weights_path = load_dir / "model.safetensors"
        if weights_path.exists():
            state = load_file(str(weights_path), device=device)
            model.load_state_dict(state, strict=True)
        else:
            # Fall back to PyTorch checkpoint
            ckpt_path = load_dir / "pytorch_model.bin"
            state = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(state, strict=True)
        model = model.to(device)
        print(f"Loaded X1 model from {load_dir} ({model.num_parameters_unique()/1e6:.1f}M unique params)")
        return model

    @classmethod
    def from_config(cls, config: X1Config) -> "X1ForCausalLM":
        return cls(config)
