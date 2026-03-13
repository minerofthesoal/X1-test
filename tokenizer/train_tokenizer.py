"""
Script to train the X1 BPE tokenizer on text data.

Usage examples:

  # Train on a local text file:
  python -m tokenizer.train_tokenizer --input data/corpus.txt --output tokenizer/ --vocab-size 32000

  # Train on a HuggingFace dataset:
  python -m tokenizer.train_tokenizer --hf-dataset wikitext --hf-split train --output tokenizer/ --vocab-size 32000

  # Quick smoke-test with a tiny vocab:
  python -m tokenizer.train_tokenizer --input data/sample.txt --output tokenizer/ --vocab-size 1000 --test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator, List


def iter_text_file(path: str, chunk_lines: int = 10_000) -> Iterator[str]:
    """Yield chunks of lines from a text file."""
    chunk: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            chunk.append(line.rstrip("\n"))
            if len(chunk) >= chunk_lines:
                yield "\n".join(chunk)
                chunk = []
    if chunk:
        yield "\n".join(chunk)


def iter_hf_dataset(name: str, split: str, text_col: str = "text", max_samples: int = -1) -> Iterator[str]:
    """Yield text samples from a HuggingFace dataset."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package not installed. Run: pip install datasets")
        sys.exit(1)

    ds = load_dataset(name, split=split, streaming=True)
    count = 0
    for sample in ds:
        text = sample.get(text_col, "")
        if text:
            yield text
            count += 1
        if max_samples > 0 and count >= max_samples:
            break


def main():
    parser = argparse.ArgumentParser(description="Train the X1 BPE tokenizer")

    # Input sources (mutually exclusive)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=str, help="Path to a local text file")
    src_group.add_argument("--hf-dataset", type=str, help="HuggingFace dataset name (e.g. 'wikitext')")

    # HF-specific
    parser.add_argument("--hf-split", type=str, default="train", help="Dataset split (default: train)")
    parser.add_argument("--hf-text-col", type=str, default="text", help="Name of the text column")
    parser.add_argument("--max-samples", type=int, default=-1, help="Max samples from HF dataset (-1 = all)")

    # Tokenizer settings
    parser.add_argument("--output", type=str, required=True, help="Directory to save tokenizer")
    parser.add_argument("--vocab-size", type=int, default=32000, help="Target vocabulary size (default: 32000)")
    parser.add_argument("--min-frequency", type=int, default=2, help="Min pair frequency to merge (default: 2)")

    # Misc
    parser.add_argument("--test", action="store_true", help="Run a quick encode/decode test after training")
    parser.add_argument("--quiet", action="store_true", help="Disable progress bars")

    args = parser.parse_args()

    # -----------------------------------------------------------------
    # Collect text samples
    # -----------------------------------------------------------------
    print(f"Collecting text samples...")
    texts: List[str] = []

    if args.input:
        path = Path(args.input)
        if not path.exists():
            print(f"ERROR: File not found: {path}")
            sys.exit(1)
        for chunk in iter_text_file(str(path)):
            texts.append(chunk)
        print(f"  Loaded {len(texts)} chunks from {path}")
    else:
        for t in iter_hf_dataset(
            args.hf_dataset,
            split=args.hf_split,
            text_col=args.hf_text_col,
            max_samples=args.max_samples,
        ):
            texts.append(t)
        print(f"  Loaded {len(texts)} samples from {args.hf_dataset}/{args.hf_split}")

    if not texts:
        print("ERROR: No text collected. Check your input source.")
        sys.exit(1)

    # -----------------------------------------------------------------
    # Train
    # -----------------------------------------------------------------
    from tokenizer.bpe_tokenizer import train_bpe

    print(f"\nTraining BPE tokenizer (vocab_size={args.vocab_size}, min_frequency={args.min_frequency})...")
    tokenizer = train_bpe(
        texts=texts,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        show_progress=not args.quiet,
    )

    # -----------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------
    tokenizer.save(args.output)

    # -----------------------------------------------------------------
    # Optional test
    # -----------------------------------------------------------------
    if args.test:
        test_strings = [
            "Hello, world! This is a test of the X1 tokenizer.",
            "The quick brown fox jumps over the lazy dog.",
            "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
            "2 + 2 = 4, π ≈ 3.14159",
        ]
        print("\n--- Tokenizer test ---")
        for text in test_strings:
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)
            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            match = "✓" if decoded == text else "✗"
            print(f"  {match}  [{len(ids)} tokens] {repr(text[:60])}")
            if decoded != text:
                print(f"      decoded: {repr(decoded[:80])}")
        print(f"\nVocab size: {tokenizer.vocab_size}")
        print(f"Special tokens: {tokenizer.special_tokens}")

    print("\nDone!")


if __name__ == "__main__":
    main()
