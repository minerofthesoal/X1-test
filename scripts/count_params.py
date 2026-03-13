"""
Print a detailed parameter count breakdown for the X1 model.

Usage:
  python -m scripts.count_params
  python -m scripts.count_params --config config.json
  python -m scripts.count_params --hidden 768 --layers 16 --heads 12 --intermediate 2048
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def count_params_detailed(config):
    from model import X1ForCausalLM
    model = X1ForCausalLM(config)

    total = 0
    rows = []
    seen = set()

    for name, param in model.named_parameters():
        param_id = id(param)
        shape = tuple(param.shape)
        n = param.numel()
        tied = param_id in seen
        seen.add(param_id)
        rows.append((name, shape, n, tied))
        if not tied:
            total += n

    # Print table
    print(f"\n{'Name':60s} {'Shape':25s} {'Params':>12s} {'Tied':>5s}")
    print("─" * 110)
    for name, shape, n, tied in rows:
        print(f"  {name:58s} {str(shape):25s} {n:12,d} {'yes' if tied else '':>5s}")

    print("─" * 110)
    print(f"{'Total unique parameters':60s} {'':25s} {total:12,d}")
    print(f"  ≈ {total/1e6:.2f}M parameters\n")

    if torch_available():
        import torch
        dummy = torch.zeros(1, 16, dtype=torch.long)
        out = model(dummy)
        print(f"Forward pass OK: logits shape = {out.logits.shape}")


def torch_available():
    try:
        import torch
        return True
    except ImportError:
        return False


def main():
    parser = argparse.ArgumentParser(description="Count X1 model parameters")
    parser.add_argument("--config",       type=str, default=None)
    parser.add_argument("--hidden",       type=int, default=640)
    parser.add_argument("--layers",       type=int, default=14)
    parser.add_argument("--heads",        type=int, default=10)
    parser.add_argument("--intermediate", type=int, default=1792)
    parser.add_argument("--vocab",        type=int, default=32000)
    parser.add_argument("--seq-len",      type=int, default=2048)
    args = parser.parse_args()

    from model.config import X1Config

    if args.config:
        config = X1Config.from_json(args.config)
    else:
        config = X1Config(
            hidden_size       = args.hidden,
            num_hidden_layers = args.layers,
            num_attention_heads = args.heads,
            intermediate_size = args.intermediate,
            vocab_size        = args.vocab,
            max_position_embeddings = args.seq_len,
        )

    print(config)
    count_params_detailed(config)


if __name__ == "__main__":
    main()
