"""X1 model configuration."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class X1Config:
    """
    Configuration for the X1 language model.

    Architecture: Transformer decoder with RoPE, RMSNorm, SwiGLU.
    Default settings yield ~91.6M parameters.
    """

    # Vocabulary
    vocab_size: int = 32000

    # Model dimensions
    hidden_size: int = 640
    intermediate_size: int = 1792       # SwiGLU FFN hidden dim (~2/3 * 4 * hidden_size, rounded)
    num_hidden_layers: int = 14
    num_attention_heads: int = 10
    num_key_value_heads: int = 10       # Set < num_attention_heads for GQA
    head_dim: int = 64                  # hidden_size // num_attention_heads

    # Positional encoding
    max_position_embeddings: int = 2048
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None

    # Normalization
    rms_norm_eps: float = 1e-5

    # Initialization
    initializer_range: float = 0.02

    # Activations
    hidden_act: str = "silu"            # used in SwiGLU gate

    # Dropout (set > 0 if you want regularization)
    attention_dropout: float = 0.0
    mlp_dropout: float = 0.0
    embed_dropout: float = 0.0

    # Generation defaults
    use_cache: bool = True
    tie_word_embeddings: bool = True

    # Special tokens
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 0
    unk_token_id: int = 3

    # Metadata
    model_type: str = "x1"
    architectures: list = field(default_factory=lambda: ["X1ForCausalLM"])

    def __post_init__(self):
        assert self.hidden_size % self.num_attention_heads == 0, (
            f"hidden_size ({self.hidden_size}) must be divisible by "
            f"num_attention_heads ({self.num_attention_heads})"
        )
        computed_head_dim = self.hidden_size // self.num_attention_heads
        if self.head_dim != computed_head_dim:
            self.head_dim = computed_head_dim
        assert self.num_key_value_heads <= self.num_attention_heads
        assert self.num_attention_heads % self.num_key_value_heads == 0

    @property
    def num_params(self) -> int:
        """Approximate parameter count (with weight tying)."""
        embed = self.vocab_size * self.hidden_size
        per_layer = (
            4 * self.hidden_size * self.hidden_size          # q, k, v, o
            + 3 * self.hidden_size * self.intermediate_size  # gate, up, down
            + 2 * self.hidden_size                           # 2x RMSNorm
        )
        final_norm = self.hidden_size
        # lm_head is tied → no extra params
        return embed + self.num_hidden_layers * per_layer + final_norm

    @classmethod
    def from_dict(cls, data: dict) -> "X1Config":
        # Filter to known fields only
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "X1Config":
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def __repr__(self) -> str:
        return (
            f"X1Config(\n"
            f"  vocab_size={self.vocab_size}, hidden_size={self.hidden_size},\n"
            f"  num_hidden_layers={self.num_hidden_layers}, "
            f"num_attention_heads={self.num_attention_heads},\n"
            f"  intermediate_size={self.intermediate_size}, "
            f"max_position_embeddings={self.max_position_embeddings},\n"
            f"  ~{self.num_params / 1e6:.1f}M parameters\n"
            f")"
        )
