"""
Evaluate the perplexity of a trained X1 model on a text file or HF dataset.

Perplexity = exp(average cross-entropy loss)

Lower perplexity = better model.
  Random baseline on 32k vocab: PPL ≈ 32000
  GPT-2 (117M) on WikiText-103:  PPL ≈ 29.41
  Reasonable for X1 after training: PPL < 30 on held-out data

Usage:
  python -m scripts.eval_perplexity \\
      --model checkpoints/x1/best \\
      --tokenizer tokenizer/ \\
      --data data/eval.txt

  python -m scripts.eval_perplexity \\
      --model checkpoints/x1/best \\
      --tokenizer tokenizer/ \\
      --hf-dataset wikitext --hf-split test
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm


def evaluate_perplexity(
    model,
    tokenizer,
    texts: List[str],
    seq_len: int = 2048,
    batch_size: int = 4,
    device: str = "cuda",
    stride: Optional[int] = None,
) -> dict:
    """
    Compute perplexity using a sliding window over each document.

    Args:
        model:      X1ForCausalLM
        tokenizer:  X1Tokenizer
        texts:      List of documents to evaluate
        seq_len:    Context window size
        batch_size: Batch size for evaluation
        device:     Compute device
        stride:     Window stride (default: seq_len // 2 for overlapping eval)

    Returns:
        dict with keys: perplexity, nll, n_tokens
    """
    if stride is None:
        stride = seq_len // 2

    model.eval()
    model = model.to(device)

    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for text in tqdm(texts, desc="Evaluating"):
            # Tokenize full document
            input_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            if len(input_ids) < 2:
                continue

            # Sliding window evaluation
            for begin in range(0, len(input_ids) - 1, stride):
                end = min(begin + seq_len, len(input_ids))
                chunk = input_ids[begin:end]
                if len(chunk) < 2:
                    break

                t = torch.tensor([chunk], dtype=torch.long, device=device)
                output = model(input_ids=t, labels=t)
                # output.loss is mean NLL over the window (excluding last token)
                n_tokens = len(chunk) - 1
                total_nll += output.loss.item() * n_tokens
                total_tokens += n_tokens

    if total_tokens == 0:
        return {"perplexity": float("inf"), "nll": float("inf"), "n_tokens": 0}

    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)
    return {"perplexity": ppl, "nll": avg_nll, "n_tokens": total_tokens}


def main():
    parser = argparse.ArgumentParser(description="Evaluate X1 perplexity")

    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--data",       type=str, help="Local text file")
    src.add_argument("--hf-dataset", type=str, help="HF dataset name")

    parser.add_argument("--hf-split",    type=str, default="test")
    parser.add_argument("--hf-text-col", type=str, default="text")
    parser.add_argument("--max-samples", type=int, default=500, help="Max documents to evaluate")

    parser.add_argument("--model",     type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--seq-len",   type=int, default=2048)
    parser.add_argument("--batch-size",type=int, default=4)
    parser.add_argument("--stride",    type=int, default=None)
    parser.add_argument("--device",    type=str, default=None)

    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model import X1ForCausalLM
    from tokenizer import X1Tokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading model from {args.model}...")
    model = X1ForCausalLM.from_pretrained(args.model, device=device)

    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = X1Tokenizer.load(args.tokenizer)

    # Load texts
    texts: List[str] = []
    if args.data:
        with open(args.data, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
                    if len(texts) >= args.max_samples:
                        break
        print(f"Loaded {len(texts)} documents from {args.data}")
    else:
        from datasets import load_dataset
        ds = load_dataset(args.hf_dataset, split=args.hf_split, streaming=True)
        for sample in ds:
            text = sample.get(args.hf_text_col, "")
            if text:
                texts.append(text)
            if len(texts) >= args.max_samples:
                break
        print(f"Loaded {len(texts)} documents from {args.hf_dataset}/{args.hf_split}")

    print(f"\nEvaluating perplexity (seq_len={args.seq_len})...")
    results = evaluate_perplexity(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=device,
        stride=args.stride,
    )

    print(f"\n{'─'*40}")
    print(f"  Perplexity:  {results['perplexity']:.2f}")
    print(f"  Avg NLL:     {results['nll']:.4f}")
    print(f"  Tokens eval: {results['n_tokens']:,}")
    print(f"{'─'*40}")


if __name__ == "__main__":
    main()
