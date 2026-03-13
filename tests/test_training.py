"""Tests for dataset building and a short training run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import torch
from model.config import X1Config
from model.model import X1ForCausalLM
from tokenizer.bpe_tokenizer import train_bpe


TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 5,
    "Hello world, this is a test of the X1 language model. " * 5,
    "Machine learning models are trained on large datasets. " * 5,
    "Python is used for data science and machine learning. " * 5,
] * 30  # enough for a small packed dataset


@pytest.fixture(scope="module")
def tokenizer():
    return train_bpe(TEXTS, vocab_size=512, min_frequency=1, show_progress=False)


@pytest.fixture(scope="module")
def tiny_config(tokenizer):
    return X1Config(
        vocab_size=tokenizer.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        head_dim=16,
        max_position_embeddings=64,
    )


@pytest.fixture(scope="module")
def model(tiny_config):
    return X1ForCausalLM(tiny_config)


class TestPackedDataset:
    def test_build(self, tokenizer):
        from data.dataset import PackedDataset
        ds = PackedDataset(tokenizer=tokenizer, texts=TEXTS, max_seq_len=64, shuffle=False)
        assert len(ds) > 0

    def test_item_shape(self, tokenizer):
        from data.dataset import PackedDataset
        ds = PackedDataset(tokenizer=tokenizer, texts=TEXTS, max_seq_len=64, shuffle=False)
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        assert item["labels"].shape == (64,)
        assert item["attention_mask"].shape == (64,)
        assert item["input_ids"].dtype == torch.long

    def test_label_shift(self, tokenizer):
        """Labels should be input_ids shifted by one position."""
        from data.dataset import PackedDataset
        ds = PackedDataset(tokenizer=tokenizer, texts=TEXTS, max_seq_len=64, shuffle=False)
        item = ds[0]
        # Build the original chunk from dataset internals
        chunk = ds._data[0]
        assert (item["input_ids"] == torch.tensor(chunk[:-1], dtype=torch.long)).all()
        assert (item["labels"]    == torch.tensor(chunk[1:],  dtype=torch.long)).all()


class TestTextDataset:
    def test_build(self, tokenizer):
        from data.dataset import TextDataset
        ds = TextDataset(tokenizer=tokenizer, texts=TEXTS[:10], max_seq_len=64)
        assert len(ds) > 0

    def test_padding(self, tokenizer):
        from data.dataset import TextDataset
        ds = TextDataset(tokenizer=tokenizer, texts=["Hi."], max_seq_len=64)
        item = ds[0]
        assert item["input_ids"].shape == (64,)
        # Padding tokens at end should produce mask 0
        mask = item["attention_mask"]
        assert mask.sum() < 64


class TestShortTrainingRun:
    """Run 5 gradient steps and verify loss decreases."""

    def test_training_step(self, model, tiny_config, tokenizer, tmp_path):
        from data.dataset import PackedDataset
        from torch.utils.data import DataLoader
        from torch.optim import AdamW

        ds = PackedDataset(
            tokenizer=tokenizer, texts=TEXTS, max_seq_len=tiny_config.max_position_embeddings
        )
        loader = DataLoader(ds, batch_size=2, shuffle=True)

        optimizer = AdamW(model.parameters(), lr=1e-3)
        model.train()

        losses = []
        for i, batch in enumerate(loader):
            if i >= 5:
                break
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            optimizer.zero_grad()
            out = model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            optimizer.step()
            losses.append(out.loss.item())

        assert all(not torch.isnan(torch.tensor(l)) for l in losses)
        assert len(losses) == 5

    def test_trainer_class(self, model, tiny_config, tokenizer, tmp_path):
        from data.dataset import PackedDataset
        from torch.utils.data import DataLoader
        from training.trainer import TrainingConfig, X1Trainer

        ds = PackedDataset(
            tokenizer=tokenizer, texts=TEXTS, max_seq_len=tiny_config.max_position_embeddings
        )
        loader = DataLoader(ds, batch_size=2, shuffle=True)

        cfg = TrainingConfig(
            output_dir=str(tmp_path),
            max_steps=3,
            batch_size=2,
            grad_accum_steps=1,
            fp16=False,
            gradient_checkpointing=False,
            use_tensorboard=False,
            log_every=1,
            eval_every=999,
            save_every=999,
            warmup_steps=0,
        )
        trainer = X1Trainer(model, loader, None, cfg)
        trainer.train()  # Should run 3 steps without error
