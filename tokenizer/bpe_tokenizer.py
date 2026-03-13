"""
X1 custom Byte-Pair Encoding (BPE) tokenizer.

Implements BPE from scratch with:
  - Byte-level fallback (no unknown-character issues)
  - Pre-tokenization via regex (GPT-2 style)
  - Special token support
  - Fast encode/decode
  - save / load in JSON format
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
    "<mask>": 4,
    "<sep>": 5,
    "<cls>": 6,
    "<nl>":  7,   # explicit newline token
}

# GPT-2-style pre-tokenization regex
# Splits on contractions, punctuation, digits, and whitespace runs
GPT2_PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d]+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bytes_to_unicode() -> Dict[int, str]:
    """
    Returns a mapping from byte values (0–255) to printable unicode characters.
    This ensures every byte can be represented as a single "character" so that
    BPE never encounters characters outside the vocabulary.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def get_pairs(word: Tuple[str, ...]) -> set:
    """Return the set of adjacent symbol pairs in a word."""
    pairs = set()
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class X1Tokenizer:
    """
    Byte-level BPE tokenizer for X1.

    Usage
    -----
    # Train (see train_tokenizer.py for the full trainer)
    tok = X1Tokenizer.train(texts, vocab_size=32000)
    tok.save("tokenizer/")

    # Load and use
    tok = X1Tokenizer.load("tokenizer/")
    ids = tok.encode("Hello, world!")
    text = tok.decode(ids)
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        merges: List[Tuple[str, str]],
        special_tokens: Optional[Dict[str, int]] = None,
    ):
        self.vocab = vocab                          # token → id
        self.id_to_token: Dict[int, str] = {v: k for k, v in vocab.items()}
        self.merges = merges                        # ordered merge rules
        self.merge_ranks: Dict[Tuple[str, str], int] = {m: i for i, m in enumerate(merges)}
        self.special_tokens = special_tokens or dict(SPECIAL_TOKENS)

        self._byte_encoder = bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}

        # BPE cache for speed
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Vocab size
        self.vocab_size = len(vocab)

    # ------------------------------------------------------------------
    # Special token helpers
    # ------------------------------------------------------------------

    @property
    def pad_token_id(self) -> int:
        return self.special_tokens.get("<pad>", 0)

    @property
    def bos_token_id(self) -> int:
        return self.special_tokens.get("<bos>", 1)

    @property
    def eos_token_id(self) -> int:
        return self.special_tokens.get("<eos>", 2)

    @property
    def unk_token_id(self) -> int:
        return self.special_tokens.get("<unk>", 3)

    # ------------------------------------------------------------------
    # Core BPE
    # ------------------------------------------------------------------

    def _bpe(self, token: str) -> Tuple[str, ...]:
        """Apply BPE merges to a single (byte-encoded) token string."""
        if token in self._bpe_cache:
            return self._bpe_cache[token]

        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            self._bpe_cache[token] = word
            return word

        while True:
            # Find the highest-priority (lowest rank) merge
            bigram = min(pairs, key=lambda p: self.merge_ranks.get(p, float("inf")))
            if bigram not in self.merge_ranks:
                break

            first, second = bigram
            new_word: List[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = get_pairs(word)

        self._bpe_cache[token] = word
        return word

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: Optional[int] = None,
    ) -> List[int]:
        """Convert a string to a list of token IDs."""
        ids: List[int] = []

        if add_bos:
            ids.append(self.bos_token_id)

        for match in GPT2_PAT.finditer(text):
            word_str = match.group()
            # Byte-encode then run BPE
            encoded = "".join(self._byte_encoder[b] for b in word_str.encode("utf-8"))
            pieces = self._bpe(encoded)
            for piece in pieces:
                ids.append(self.vocab.get(piece, self.unk_token_id))

        if add_eos:
            ids.append(self.eos_token_id)

        if max_length is not None:
            ids = ids[:max_length]

        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back to a string."""
        special_ids = set(self.special_tokens.values())
        tokens = []
        for i in ids:
            if skip_special_tokens and i in special_ids:
                continue
            tokens.append(self.id_to_token.get(i, "<unk>"))
        byte_str = "".join(tokens)
        raw_bytes = bytes([self._byte_decoder.get(c, ord(c)) for c in byte_str])
        return raw_bytes.decode("utf-8", errors="replace")

    def encode_batch(
        self,
        texts: List[str],
        add_bos: bool = False,
        add_eos: bool = False,
        pad: bool = True,
        max_length: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """
        Encode a batch of texts.

        Returns:
            (input_ids, attention_masks) — both as List[List[int]]
        """
        encoded = [self.encode(t, add_bos=add_bos, add_eos=add_eos, max_length=max_length)
                   for t in texts]
        if not pad:
            masks = [[1] * len(ids) for ids in encoded]
            return encoded, masks

        max_len = max(len(ids) for ids in encoded)
        padded, masks = [], []
        for ids in encoded:
            pad_len = max_len - len(ids)
            padded.append(ids + [self.pad_token_id] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)
        return padded, masks

    def __len__(self) -> int:
        return self.vocab_size

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------

    def save(self, directory: str | Path):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
            "special_tokens": self.special_tokens,
        }
        with open(directory / "tokenizer.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Tokenizer saved to {directory / 'tokenizer.json'} (vocab_size={self.vocab_size})")

    @classmethod
    def load(cls, directory: str | Path) -> "X1Tokenizer":
        directory = Path(directory)
        path = directory / "tokenizer.json"
        if not path.exists():
            # Maybe they passed the json file directly
            path = Path(directory)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        merges = [tuple(m) for m in data["merges"]]
        return cls(
            vocab=data["vocab"],
            merges=merges,
            special_tokens=data.get("special_tokens", SPECIAL_TOKENS),
        )


# ---------------------------------------------------------------------------
# Minimal tokenizer trainer (used by train_tokenizer.py)
# ---------------------------------------------------------------------------

def _get_stats(vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, str], int]:
    """Count all adjacent pairs across all words."""
    pairs: Dict[Tuple[str, str], int] = defaultdict(int)
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


def _merge_vocab(
    pair: Tuple[str, str],
    vocab: Dict[Tuple[str, ...], int],
) -> Dict[Tuple[str, ...], int]:
    """Merge all occurrences of `pair` in the vocabulary."""
    bigram = " ".join(pair)
    merged = pair[0] + pair[1]
    new_vocab: Dict[Tuple[str, ...], int] = {}
    for word, freq in vocab.items():
        # Replace the pair in the word
        new_word: List[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(merged)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab


def train_bpe(
    texts: List[str],
    vocab_size: int = 32000,
    min_frequency: int = 2,
    special_tokens: Optional[Dict[str, int]] = None,
    show_progress: bool = True,
) -> X1Tokenizer:
    """
    Train a byte-level BPE tokenizer on a list of strings.

    Args:
        texts:          Raw text samples
        vocab_size:     Target vocabulary size
        min_frequency:  Ignore pairs seen fewer times than this
        special_tokens: Dict mapping special token strings to IDs
        show_progress:  Show a tqdm progress bar

    Returns:
        A trained X1Tokenizer
    """
    special_tokens = special_tokens or dict(SPECIAL_TOKENS)
    byte_encoder = bytes_to_unicode()

    # --- Step 1: Build initial character-level vocabulary ---
    # Word: tuple of byte-encoded chars, e.g. ("H", "e", "l", "l", "o")
    raw_vocab: Dict[Tuple[str, ...], int] = defaultdict(int)

    if show_progress:
        texts = tqdm(texts, desc="Building initial vocab")

    for text in texts:
        for match in GPT2_PAT.finditer(text):
            word_str = match.group()
            encoded = tuple(byte_encoder[b] for b in word_str.encode("utf-8"))
            raw_vocab[encoded] += 1

    # Drop rare words
    raw_vocab = {w: f for w, f in raw_vocab.items() if f >= min_frequency}

    # Build starting vocab: one entry per unique character
    vocab: Dict[str, int] = {}
    # Reserve slots for special tokens
    for token, idx in sorted(special_tokens.items(), key=lambda x: x[1]):
        vocab[token] = idx
    next_id = max(special_tokens.values()) + 1

    # Add all base characters (byte-level, so always 256 + special)
    for word in raw_vocab:
        for ch in word:
            if ch not in vocab:
                vocab[ch] = next_id
                next_id += 1

    merges: List[Tuple[str, str]] = []
    num_merges = vocab_size - len(vocab)

    bar = tqdm(total=num_merges, desc="Learning BPE merges") if show_progress else None

    for _ in range(num_merges):
        pairs = _get_stats(raw_vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        if pairs[best] < min_frequency:
            break
        merges.append(best)
        raw_vocab = _merge_vocab(best, raw_vocab)
        merged_token = best[0] + best[1]
        if merged_token not in vocab:
            vocab[merged_token] = next_id
            next_id += 1
        if bar:
            bar.update(1)

    if bar:
        bar.close()

    print(f"Trained BPE tokenizer: {len(vocab)} tokens, {len(merges)} merges")
    return X1Tokenizer(vocab=vocab, merges=merges, special_tokens=special_tokens)
