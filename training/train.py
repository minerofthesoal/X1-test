"""
X1 pre-training entry point.

Usage:
  # Train on a local text file:
  python -m training.train --data data/corpus.txt --tokenizer tokenizer/ --output checkpoints/x1

  # Train on a HuggingFace dataset (streaming):
  python -m training.train --hf-dataset wikitext --tokenizer tokenizer/ --output checkpoints/x1

  # Resume from checkpoint:
  python -m training.train --data data/corpus.txt --tokenizer tokenizer/ \\
      --output checkpoints/x1 --resume checkpoints/x1/step_5000

  # Fine-tune a pretrained model:
  python -m training.train --data data/finetune.txt --tokenizer tokenizer/ \\
      --model checkpoints/x1/best --output checkpoints/x1-ft \\
      --lr 1e-5 --max-steps 10000 --warmup 500 --no-grad-ckpt

Hardware recommendations (GTX 1080, 8 GB VRAM):
  --batch-size 4 --grad-accum 8 --fp16 --grad-ckpt
  Effective batch size: 32 sequences × 2048 tokens = 65,536 tokens/step
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import List, Optional

import torch
import numpy as np


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_text_file(path: str) -> List[str]:
    texts = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                texts.append(line)
    return texts


def main():
    parser = argparse.ArgumentParser(
        description="Train X1 (~91M param LLM) from scratch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Data ---
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--data", type=str, help="Path to a local text file (one document per line, or free-form)")
    data_group.add_argument("--hf-dataset", type=str, help="HuggingFace dataset name (e.g. 'wikitext')")
    parser.add_argument("--hf-split", type=str, default="train", help="HF dataset split")
    parser.add_argument("--hf-text-col", type=str, default="text", help="HF text column name")
    parser.add_argument("--eval-data", type=str, default=None, help="Path to eval text file (optional)")
    parser.add_argument("--eval-split", type=str, default="validation", help="HF eval split")

    # --- Model ---
    parser.add_argument("--model", type=str, default=None,
                        help="Load pretrained model from this path (for fine-tuning)")
    parser.add_argument("--config", type=str, default="config.json",
                        help="Model config JSON (used when training from scratch)")

    # --- Tokenizer ---
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer directory")

    # --- Output ---
    parser.add_argument("--output", type=str, default="checkpoints/x1", help="Output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint directory")

    # --- Training hyperparams ---
    parser.add_argument("--batch-size",  type=int,   default=4,      help="Physical batch size per step")
    parser.add_argument("--grad-accum",  type=int,   default=8,      help="Gradient accumulation steps")
    parser.add_argument("--max-steps",   type=int,   default=100_000, help="Total optimizer steps")
    parser.add_argument("--warmup",      type=int,   default=2000,   help="LR warmup steps")
    parser.add_argument("--lr",          type=float, default=3e-4,   help="Peak learning rate")
    parser.add_argument("--min-lr-ratio",type=float, default=0.1,    help="Min LR as fraction of peak LR")
    parser.add_argument("--weight-decay",type=float, default=0.1)
    parser.add_argument("--grad-clip",   type=float, default=1.0)
    parser.add_argument("--seq-len",     type=int,   default=2048,   help="Training sequence length")
    parser.add_argument("--seed",        type=int,   default=42)

    # --- Precision ---
    parser.add_argument("--fp16",    action="store_true", default=True,  help="Use FP16 mixed precision (recommended for 1080)")
    parser.add_argument("--bf16",    action="store_true", default=False, help="Use BF16 (Ampere+ only, e.g. 3080/A100)")
    parser.add_argument("--no-fp16", action="store_false", dest="fp16",  help="Disable FP16")

    # --- Memory ---
    parser.add_argument("--grad-ckpt",    action="store_true", default=True, help="Gradient checkpointing")
    parser.add_argument("--no-grad-ckpt", action="store_false", dest="grad_ckpt")
    parser.add_argument("--compile",      action="store_true", default=False, help="torch.compile (faster, longer startup)")

    # --- Logging ---
    parser.add_argument("--log-every",  type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--no-tb",      action="store_true", help="Disable TensorBoard")
    parser.add_argument("--num-workers",type=int, default=4)

    args = parser.parse_args()

    set_seed(args.seed)

    # ------------------------------------------------------------------
    # Load tokenizer
    # ------------------------------------------------------------------
    from tokenizer import X1Tokenizer
    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = X1Tokenizer.load(args.tokenizer)
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # ------------------------------------------------------------------
    # Load / create model
    # ------------------------------------------------------------------
    from model import X1ForCausalLM, X1Config

    if args.model:
        print(f"Loading pretrained model from {args.model}...")
        model = X1ForCausalLM.from_pretrained(args.model)
    else:
        config_path = args.config if os.path.exists(args.config) else "config.json"
        print(f"Initializing model from scratch using {config_path}...")
        config = X1Config.from_json(config_path)
        config.vocab_size = tokenizer.vocab_size
        model = X1ForCausalLM(config)
        print(f"  {config}")

    n_params = model.num_parameters_unique() if hasattr(model, "num_parameters_unique") else sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params / 1e6:.1f}M")

    # ------------------------------------------------------------------
    # Build datasets
    # ------------------------------------------------------------------
    from data import PackedDataset, build_dataloader

    print("\nBuilding datasets...")
    if args.data:
        print(f"  Loading train data from {args.data}...")
        train_texts = load_text_file(args.data)
        print(f"  {len(train_texts)} documents loaded")
    else:
        from data.dataset import HFStreamingDataset
        # For HF streaming, we use the iterable dataset directly
        train_texts = None

    if train_texts is not None:
        train_ds = PackedDataset(
            tokenizer=tokenizer,
            texts=train_texts,
            max_seq_len=args.seq_len,
            shuffle=True,
            seed=args.seed,
        )
        train_loader = build_dataloader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
        )
    else:
        from data.dataset import HFStreamingDataset
        from torch.utils.data import DataLoader
        train_ds = HFStreamingDataset(
            hf_dataset_name=args.hf_dataset,
            tokenizer=tokenizer,
            split=args.hf_split,
            text_column=args.hf_text_col,
            max_seq_len=args.seq_len,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )

    # Eval dataset (optional)
    eval_loader = None
    if args.eval_data and os.path.exists(args.eval_data):
        eval_texts = load_text_file(args.eval_data)
        eval_ds = PackedDataset(
            tokenizer=tokenizer,
            texts=eval_texts,
            max_seq_len=args.seq_len,
            shuffle=False,
        )
        eval_loader = build_dataloader(eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        print(f"  Eval: {len(eval_ds)} samples")
    elif args.hf_dataset and not args.eval_data:
        from data.dataset import HFStreamingDataset
        from torch.utils.data import DataLoader
        eval_ds = HFStreamingDataset(
            hf_dataset_name=args.hf_dataset,
            tokenizer=tokenizer,
            split=args.eval_split,
            text_column=args.hf_text_col,
            max_seq_len=args.seq_len,
        )
        eval_loader = DataLoader(eval_ds, batch_size=args.batch_size, num_workers=2)

    # ------------------------------------------------------------------
    # Build trainer config
    # ------------------------------------------------------------------
    from training.trainer import TrainingConfig, X1Trainer

    cfg = TrainingConfig(
        output_dir          = args.output,
        tokenizer_dir       = args.tokenizer,
        max_seq_len         = args.seq_len,
        batch_size          = args.batch_size,
        grad_accum_steps    = args.grad_accum,
        learning_rate       = args.lr,
        min_lr_ratio        = args.min_lr_ratio,
        weight_decay        = args.weight_decay,
        grad_clip           = args.grad_clip,
        warmup_steps        = args.warmup,
        max_steps           = args.max_steps,
        fp16                = args.fp16 and not args.bf16,
        bf16                = args.bf16,
        gradient_checkpointing = args.grad_ckpt,
        compile_model       = args.compile,
        log_every           = args.log_every,
        eval_every          = args.eval_every,
        save_every          = args.save_every,
        use_tensorboard     = not args.no_tb,
        seed                = args.seed,
        num_workers         = args.num_workers,
        resume_from         = args.resume,
    )

    # ------------------------------------------------------------------
    # Train!
    # ------------------------------------------------------------------
    trainer = X1Trainer(model, train_loader, eval_loader, cfg)
    trainer.train()


if __name__ == "__main__":
    main()
