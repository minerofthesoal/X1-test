"""
Dataset utilities for X1 training.

Provides two main dataset classes:

  TextDataset    — tokenizes each document independently, returns fixed-length
                   windows with labels shifted by 1 for next-token prediction.

  PackedDataset  — concatenates all tokens and slices into non-overlapping
                   chunks of max_seq_len. More GPU-efficient than TextDataset
                   because there is no padding.
"""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


# ---------------------------------------------------------------------------
# TextDataset  (document-level, with padding)
# ---------------------------------------------------------------------------

class TextDataset(Dataset):
    """
    Dataset that tokenizes text documents and returns overlapping windows.

    Each item is a dict with:
      input_ids      : LongTensor (seq_len,)
      attention_mask : LongTensor (seq_len,)  — 1 for real tokens, 0 for pad
      labels         : LongTensor (seq_len,)  — same as input_ids but -100 for pad

    The model's cross-entropy loss should use `ignore_index=-100`.
    """

    def __init__(
        self,
        tokenizer,
        texts: List[str],
        max_seq_len: int = 2048,
        stride: int = 0,          # 0 = non-overlapping, else overlap by stride tokens
        add_bos: bool = True,
        add_eos: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.stride = stride if stride > 0 else max_seq_len
        self.add_bos = add_bos
        self.add_eos = add_eos

        # Tokenize all texts
        self._examples: List[List[int]] = []
        for text in texts:
            ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
            if len(ids) < 2:
                continue
            # Slice into windows
            for start in range(0, max(1, len(ids) - 1), self.stride):
                chunk = ids[start : start + max_seq_len]
                if len(chunk) < 2:
                    break
                self._examples.append(chunk)

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self._examples[idx]
        seq_len = len(ids)
        pad_len = self.max_seq_len - seq_len

        input_ids = ids + [self.tokenizer.pad_token_id] * pad_len
        attention_mask = [1] * seq_len + [0] * pad_len
        labels = ids + [-100] * pad_len

        return {
            "input_ids":      torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# PackedDataset  (packed, no padding — more efficient)
# ---------------------------------------------------------------------------

class PackedDataset(Dataset):
    """
    Concatenates all tokenized text, then slices into non-overlapping chunks.
    No padding: every sample is exactly max_seq_len tokens.

    Much more GPU-efficient than TextDataset for pre-training.

    Special tokens:
      - BOS is prepended to each document.
      - EOS is appended to each document.
      - Documents are concatenated end-to-end before chunking.
    """

    def __init__(
        self,
        tokenizer,
        texts: List[str],
        max_seq_len: int = 2048,
        add_bos: bool = True,
        add_eos: bool = True,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.max_seq_len = max_seq_len

        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(texts)

        # Concatenate all tokens
        all_ids: List[int] = []
        for text in texts:
            ids = tokenizer.encode(text, add_bos=add_bos, add_eos=add_eos)
            all_ids.extend(ids)

        # Slice into chunks of max_seq_len + 1 (need +1 for label shift)
        chunk_size = max_seq_len + 1
        n_chunks = len(all_ids) // chunk_size
        all_ids = all_ids[: n_chunks * chunk_size]

        self._data = np.array(all_ids, dtype=np.int32).reshape(n_chunks, chunk_size)
        print(f"PackedDataset: {n_chunks} chunks × {max_seq_len} tokens = {n_chunks * max_seq_len:,} total tokens")

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        chunk = self._data[idx]
        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        labels    = torch.tensor(chunk[1:],  dtype=torch.long)
        attention_mask = torch.ones(self.max_seq_len, dtype=torch.long)
        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "labels":         labels,
        }


# ---------------------------------------------------------------------------
# Streaming HuggingFace dataset wrapper
# ---------------------------------------------------------------------------

class HFStreamingDataset(IterableDataset):
    """
    Wraps a HuggingFace streaming dataset for pre-training.
    Packs tokens into max_seq_len chunks on the fly.
    """

    def __init__(
        self,
        hf_dataset_name: str,
        tokenizer,
        split: str = "train",
        text_column: str = "text",
        max_seq_len: int = 2048,
        buffer_size: int = 10000,
    ):
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Install 'datasets': pip install datasets")

        self.ds = load_dataset(hf_dataset_name, split=split, streaming=True)
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.max_seq_len = max_seq_len
        self.buffer_size = buffer_size

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        buffer: List[int] = []
        chunk_size = self.max_seq_len + 1

        for sample in self.ds:
            text = sample.get(self.text_column, "")
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
            buffer.extend(ids)

            while len(buffer) >= chunk_size:
                chunk = buffer[:chunk_size]
                buffer = buffer[chunk_size:]
                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels    = torch.tensor(chunk[1:],  dtype=torch.long)
                yield {
                    "input_ids":      input_ids,
                    "attention_mask": torch.ones(self.max_seq_len, dtype=torch.long),
                    "labels":         labels,
                }


# ---------------------------------------------------------------------------
# DataLoader builder
# ---------------------------------------------------------------------------

def build_dataloader(
    dataset: Union[TextDataset, PackedDataset],
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a standard DataLoader from a dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
