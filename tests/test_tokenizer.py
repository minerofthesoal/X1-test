"""Tests for the X1 BPE tokenizer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from tokenizer.bpe_tokenizer import X1Tokenizer, train_bpe, SPECIAL_TOKENS


SAMPLE_TEXTS = [
    "Hello, world! This is a test.",
    "The quick brown fox jumps over the lazy dog.",
    "Machine learning is a subset of artificial intelligence.",
    "Python is a great programming language for data science.",
    "x = 42; y = x * 2 + 1\nprint(f'y = {y}')",
    "The year 2024 brings many new advances in AI research.",
] * 20  # Repeat to get enough data for BPE


@pytest.fixture(scope="module")
def tiny_tokenizer():
    """A tokenizer trained on sample texts with small vocab."""
    return train_bpe(SAMPLE_TEXTS, vocab_size=500, min_frequency=1, show_progress=False)


class TestBPETokenizer:
    def test_train(self, tiny_tokenizer):
        assert tiny_tokenizer.vocab_size <= 500
        assert tiny_tokenizer.vocab_size > 0
        assert len(tiny_tokenizer.merges) > 0

    def test_encode_decode_roundtrip(self, tiny_tokenizer):
        for text in SAMPLE_TEXTS[:5]:
            ids = tiny_tokenizer.encode(text)
            decoded = tiny_tokenizer.decode(ids, skip_special_tokens=False)
            assert decoded == text, f"Roundtrip failed:\n  in:  {repr(text)}\n  out: {repr(decoded)}"

    def test_special_tokens(self, tiny_tokenizer):
        assert tiny_tokenizer.bos_token_id in tiny_tokenizer.id_to_token
        assert tiny_tokenizer.eos_token_id in tiny_tokenizer.id_to_token
        assert tiny_tokenizer.pad_token_id in tiny_tokenizer.id_to_token

    def test_add_bos_eos(self, tiny_tokenizer):
        ids = tiny_tokenizer.encode("Hello", add_bos=True, add_eos=True)
        assert ids[0] == tiny_tokenizer.bos_token_id
        assert ids[-1] == tiny_tokenizer.eos_token_id

    def test_encode_batch(self, tiny_tokenizer):
        texts = ["Hello", "Hello, world!", "A longer sentence with more tokens."]
        ids, masks = tiny_tokenizer.encode_batch(texts, pad=True)
        # All same length
        assert len(set(len(i) for i in ids)) == 1
        # Masks are correct
        for seq_ids, seq_mask in zip(ids, masks):
            assert all(m == 1 for i, m in zip(seq_ids, seq_mask) if i != tiny_tokenizer.pad_token_id)

    def test_max_length(self, tiny_tokenizer):
        long_text = " ".join(["word"] * 1000)
        ids = tiny_tokenizer.encode(long_text, max_length=50)
        assert len(ids) <= 50

    def test_save_load(self, tiny_tokenizer, tmp_path):
        tiny_tokenizer.save(tmp_path)
        loaded = X1Tokenizer.load(tmp_path)
        assert loaded.vocab_size == tiny_tokenizer.vocab_size
        assert loaded.merges == tiny_tokenizer.merges

        # Same outputs
        text = SAMPLE_TEXTS[0]
        assert tiny_tokenizer.encode(text) == loaded.encode(text)

    def test_unicode(self, tiny_tokenizer):
        """Byte-level BPE handles arbitrary unicode without errors."""
        texts = ["café", "naïve", "日本語", "中文", "한국어", "العربية", "Ñoño"]
        for text in texts:
            ids = tiny_tokenizer.encode(text)
            assert len(ids) > 0
            # Decode should not crash
            decoded = tiny_tokenizer.decode(ids)
            assert isinstance(decoded, str)

    def test_empty_string(self, tiny_tokenizer):
        ids = tiny_tokenizer.encode("")
        assert ids == []

    def test_bpe_cache(self, tiny_tokenizer):
        """Encoding same text twice should give identical results."""
        text = "Hello, world!"
        assert tiny_tokenizer.encode(text) == tiny_tokenizer.encode(text)

    def test_default_special_tokens(self, tiny_tokenizer):
        for name, idx in SPECIAL_TOKENS.items():
            assert name in tiny_tokenizer.vocab, f"Special token {name} missing from vocab"


class TestTokenizerFromScratch:
    """Test training a fresh tokenizer with default config."""

    def test_large_vocab(self):
        texts = SAMPLE_TEXTS * 10
        tok = train_bpe(texts, vocab_size=1000, min_frequency=1, show_progress=False)
        assert tok.vocab_size <= 1000
        # Can encode and decode
        text = "Hello, world!"
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        assert decoded == text
