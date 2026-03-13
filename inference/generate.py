"""
X1 text generation with multiple sampling strategies.

Supports:
  - Greedy decoding
  - Temperature sampling
  - Top-k sampling
  - Top-p (nucleus) sampling
  - Repetition penalty
  - KV-cache (fast autoregressive generation)
  - Streaming (token-by-token callback)

Usage:
  # CLI:
  python -m inference.generate \\
      --model checkpoints/x1/best \\
      --tokenizer tokenizer/ \\
      --prompt "Once upon a time" \\
      --max-new-tokens 200 \\
      --temperature 0.8 \\
      --top-p 0.9

  # Python API:
  from inference import X1Generator
  gen = X1Generator.from_pretrained("checkpoints/x1/best", "tokenizer/")
  text = gen.generate("Once upon a time", max_new_tokens=200)
  print(text)
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, List, Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Zero out all logits except the top-k."""
    if k <= 0:
        return logits
    top_values, _ = torch.topk(logits, k)
    min_val = top_values[..., -1].unsqueeze(-1)
    return logits.masked_fill(logits < min_val, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep only tokens whose cumulative probability ≤ p."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # Remove tokens with cumulative probability above the threshold
    sorted_indices_to_remove = cumulative_probs - F.softmax(sorted_logits, dim=-1) > p
    sorted_logits[sorted_indices_to_remove] = float("-inf")
    # Scatter back
    return logits.scatter(-1, sorted_indices, sorted_logits)


def apply_repetition_penalty(logits: torch.Tensor, input_ids: torch.Tensor, penalty: float) -> torch.Tensor:
    """Penalize tokens that already appear in the context."""
    if penalty == 1.0:
        return logits
    score = logits.gather(-1, input_ids)
    score = torch.where(score < 0, score * penalty, score / penalty)
    return logits.scatter(-1, input_ids, score)


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

class X1Generator:
    """
    High-level text generator for X1ForCausalLM.

    Example
    -------
    gen = X1Generator.from_pretrained("checkpoints/x1/best", "tokenizer/")
    print(gen.generate("The theory of relativity states that", max_new_tokens=150, temperature=0.8))
    """

    def __init__(self, model, tokenizer, device: Optional[str] = None):
        self.tokenizer = tokenizer
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        tokenizer_dir: str,
        device: Optional[str] = None,
    ) -> "X1Generator":
        from model import X1ForCausalLM
        from tokenizer import X1Tokenizer

        print(f"Loading model from {model_dir}...")
        model = X1ForCausalLM.from_pretrained(model_dir, device=device or "cpu")

        print(f"Loading tokenizer from {tokenizer_dir}...")
        tokenizer = X1Tokenizer.load(tokenizer_dir)

        return cls(model, tokenizer, device=device)

    # ------------------------------------------------------------------
    # Core generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 200,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        num_beams: int = 1,         # > 1 enables beam search (slow, no KV-cache)
        eos_token_id: Optional[int] = None,
        stop_strings: Optional[List[str]] = None,
        stream: bool = False,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Generate text continuing from `prompt`.

        Args:
            prompt:             Input text
            max_new_tokens:     Maximum number of tokens to generate
            temperature:        Sampling temperature (1.0 = no change, <1 = sharper)
            top_k:              Keep only top-k logits (0 = disabled)
            top_p:              Nucleus sampling threshold (1.0 = disabled)
            repetition_penalty: Penalize repeated tokens (1.0 = no penalty)
            do_sample:          True = sample, False = greedy
            eos_token_id:       Stop at this token (defaults to tokenizer.eos_token_id)
            stop_strings:       Stop if any of these strings appear in the output
            stream:             Print tokens as they are generated
            stream_callback:    Called with each new token string (implies stream=True)

        Returns:
            Generated text (NOT including the prompt).
        """
        if stream_callback is not None:
            stream = True

        eos_id = eos_token_id if eos_token_id is not None else self.tokenizer.eos_token_id

        # Encode prompt
        input_ids = self.tokenizer.encode(prompt, add_bos=True)
        input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        generated_ids: List[int] = []

        if num_beams > 1:
            return self._beam_search(
                input_tensor, max_new_tokens=max_new_tokens,
                num_beams=num_beams, eos_token_id=eos_id,
            )

        # Autoregressive generation with KV-cache
        past_key_values = None
        current_ids = input_tensor

        for _ in range(max_new_tokens):
            output = self.model(
                input_ids=current_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = output.logits[:, -1, :]          # (1, vocab_size)
            past_key_values = output.past_key_values

            # Repetition penalty on all generated + context tokens
            all_ids = torch.tensor(
                [input_ids + generated_ids], dtype=torch.long, device=self.device
            )
            logits = apply_repetition_penalty(logits, all_ids, repetition_penalty)

            if do_sample and temperature != 1.0:
                logits = logits / temperature

            logits = top_k_filter(logits, top_k)
            logits = top_p_filter(logits, top_p)

            if do_sample:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            token_id = next_token.item()
            generated_ids.append(token_id)

            # Stream
            if stream:
                token_str = self.tokenizer.decode([token_id], skip_special_tokens=True)
                if stream_callback:
                    stream_callback(token_str)
                else:
                    print(token_str, end="", flush=True)

            if token_id == eos_id:
                break

            # Stop string check
            if stop_strings:
                so_far = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if any(s in so_far for s in stop_strings):
                    break

            # Prepare next input: just the new token (KV-cache holds the rest)
            current_ids = next_token

        if stream:
            print()  # newline after streamed output

        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Beam search (simple implementation, no KV-cache)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _beam_search(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        num_beams: int,
        eos_token_id: int,
    ) -> str:
        """Simple beam search (for high-quality short outputs)."""
        import math
        vocab_size = self.tokenizer.vocab_size
        device = self.device

        # beams: list of (log_prob, token_ids_list)
        beams = [(0.0, input_ids[0].tolist())]
        completed = []

        for step in range(max_new_tokens):
            all_candidates = []
            for score, seq in beams:
                if seq and seq[-1] == eos_token_id:
                    completed.append((score, seq))
                    continue
                t = torch.tensor([seq], dtype=torch.long, device=device)
                output = self.model(input_ids=t)
                logits = output.logits[0, -1, :]
                log_probs = F.log_softmax(logits, dim=-1)
                top_log_probs, top_ids = torch.topk(log_probs, num_beams)
                for lp, tid in zip(top_log_probs.tolist(), top_ids.tolist()):
                    all_candidates.append((score + lp, seq + [tid]))

            # Keep top beams
            all_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = all_candidates[:num_beams]

            # Early exit if all beams ended
            if all(seq and seq[-1] == eos_token_id for _, seq in beams):
                break

        # Gather completed + remaining beams
        best = max(completed + beams, key=lambda x: x[0])
        seq = best[1][input_ids.shape[1]:]  # strip prompt
        return self.tokenizer.decode(seq, skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Batch generation
    # ------------------------------------------------------------------

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 200,
        **kwargs,
    ) -> List[str]:
        """Generate completions for multiple prompts (one by one)."""
        return [self.generate(p, max_new_tokens=max_new_tokens, **kwargs) for p in prompts]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate text with X1")
    parser.add_argument("--model",      type=str, required=True, help="Path to model directory")
    parser.add_argument("--tokenizer",  type=str, required=True, help="Path to tokenizer directory")
    parser.add_argument("--prompt",     type=str, default=None,  help="Input prompt (omit for interactive mode)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature",    type=float, default=0.8)
    parser.add_argument("--top-k",          type=int,   default=50)
    parser.add_argument("--top-p",          type=float, default=0.9)
    parser.add_argument("--rep-penalty",    type=float, default=1.1, dest="repetition_penalty")
    parser.add_argument("--greedy",         action="store_true", help="Greedy decoding (no sampling)")
    parser.add_argument("--beam-search",    type=int, default=1, dest="num_beams", help="Beam width (>1 = beam search)")
    parser.add_argument("--device",         type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument("--no-stream",      action="store_true", help="Don't stream tokens")
    args = parser.parse_args()

    gen = X1Generator.from_pretrained(args.model, args.tokenizer, device=args.device)

    generate_kwargs = dict(
        max_new_tokens      = args.max_new_tokens,
        temperature         = args.temperature,
        top_k               = args.top_k,
        top_p               = args.top_p,
        repetition_penalty  = args.repetition_penalty,
        do_sample           = not args.greedy,
        num_beams           = args.num_beams,
        stream              = not args.no_stream and args.num_beams == 1,
    )

    if args.prompt:
        print(f"\nPrompt: {args.prompt}\n")
        print("─" * 60)
        result = gen.generate(args.prompt, **generate_kwargs)
        if args.no_stream:
            print(result)
    else:
        # Interactive mode
        print("X1 interactive generation (Ctrl+C to exit)\n")
        while True:
            try:
                prompt = input(">>> ").strip()
                if not prompt:
                    continue
                print()
                result = gen.generate(prompt, **generate_kwargs)
                if args.no_stream:
                    print(result)
                print()
            except KeyboardInterrupt:
                print("\nBye!")
                break


if __name__ == "__main__":
    main()
