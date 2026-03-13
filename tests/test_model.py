"""Tests for X1 model architecture."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import torch
from model.config import X1Config
from model.model import X1ForCausalLM


# Use a tiny config for fast tests
@pytest.fixture
def tiny_config():
    return X1Config(
        vocab_size=1000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=128,
    )


@pytest.fixture
def tiny_model(tiny_config):
    return X1ForCausalLM(tiny_config)


class TestX1Config:
    def test_default_config(self):
        cfg = X1Config()
        assert cfg.vocab_size == 32000
        assert cfg.hidden_size == 640
        assert cfg.num_hidden_layers == 14

    def test_param_count(self):
        cfg = X1Config()
        # Should be around 91M
        assert 85e6 < cfg.num_params < 100e6, f"Expected ~91M params, got {cfg.num_params/1e6:.1f}M"

    def test_head_dim_computed(self):
        cfg = X1Config(hidden_size=512, num_attention_heads=8)
        assert cfg.head_dim == 64

    def test_invalid_config_raises(self):
        with pytest.raises(AssertionError):
            X1Config(hidden_size=64, num_attention_heads=10)  # 64 / 10 not integer

    def test_save_load(self, tmp_path, tiny_config):
        tiny_config.save(tmp_path / "config.json")
        loaded = X1Config.from_json(tmp_path / "config.json")
        assert loaded.hidden_size == tiny_config.hidden_size
        assert loaded.num_hidden_layers == tiny_config.num_hidden_layers


class TestX1Model:
    def test_forward_shape(self, tiny_model, tiny_config):
        B, S = 2, 16
        input_ids = torch.randint(0, tiny_config.vocab_size, (B, S))
        out = tiny_model(input_ids=input_ids)
        assert out.logits.shape == (B, S, tiny_config.vocab_size)
        assert out.loss is None

    def test_forward_with_labels(self, tiny_model, tiny_config):
        B, S = 2, 16
        input_ids = torch.randint(0, tiny_config.vocab_size, (B, S))
        labels = input_ids.clone()
        out = tiny_model(input_ids=input_ids, labels=labels)
        assert out.loss is not None
        assert out.loss.item() > 0
        assert not torch.isnan(out.loss)

    def test_loss_with_ignore_index(self, tiny_model, tiny_config):
        B, S = 2, 16
        input_ids = torch.randint(0, tiny_config.vocab_size, (B, S))
        labels = input_ids.clone()
        labels[:, :8] = -100  # ignore first half
        out = tiny_model(input_ids=input_ids, labels=labels)
        assert not torch.isnan(out.loss)

    def test_kv_cache(self, tiny_model, tiny_config):
        """KV-cache should give same output as full forward pass."""
        tiny_model.eval()
        S = 8
        input_ids = torch.randint(0, tiny_config.vocab_size, (1, S))

        # Full pass
        with torch.no_grad():
            out_full = tiny_model(input_ids=input_ids, use_cache=False)

        # Cached pass token by token
        with torch.no_grad():
            past_kv = None
            logits_cached = []
            for i in range(S):
                token = input_ids[:, i:i+1]
                out = tiny_model(input_ids=token, past_key_values=past_kv, use_cache=True)
                logits_cached.append(out.logits[:, -1:, :])
                past_kv = out.past_key_values

        logits_cat = torch.cat(logits_cached, dim=1)
        torch.testing.assert_close(out_full.logits, logits_cat, atol=1e-4, rtol=1e-4)

    def test_param_count(self, tiny_config):
        model = X1ForCausalLM(tiny_config)
        n = model.num_parameters_unique()
        assert n > 0
        print(f"Tiny model params: {n:,}")

    def test_full_model_params(self):
        cfg = X1Config()
        model = X1ForCausalLM(cfg)
        n = model.num_parameters_unique()
        # Should be within 5% of 91.6M
        target = 91_605_120
        assert abs(n - target) / target < 0.05, f"Got {n/1e6:.2f}M, expected ~91.6M"

    def test_save_load(self, tmp_path, tiny_model, tiny_config):
        tiny_model.save_pretrained(tmp_path)
        loaded = X1ForCausalLM.from_pretrained(tmp_path, device="cpu")
        input_ids = torch.randint(0, tiny_config.vocab_size, (1, 8))
        with torch.no_grad():
            out1 = tiny_model(input_ids)
            out2 = loaded(input_ids)
        torch.testing.assert_close(out1.logits, out2.logits)

    def test_gradient_checkpointing(self, tiny_model, tiny_config):
        tiny_model.gradient_checkpointing_enable()
        B, S = 2, 16
        input_ids = torch.randint(0, tiny_config.vocab_size, (B, S))
        labels = input_ids.clone()
        out = tiny_model(input_ids=input_ids, labels=labels)
        out.loss.backward()
        # Check gradients exist
        for p in tiny_model.parameters():
            if p.requires_grad and p.grad is not None:
                assert not torch.isnan(p.grad).any()


class TestAttention:
    def test_rope(self):
        from model.layers import precompute_freqs_cis, apply_rotary_emb
        freqs = precompute_freqs_cis(dim=64, max_seq_len=128, theta=10000.0)
        assert freqs.shape == (128, 32)
        assert freqs.dtype == torch.complex64

    def test_rms_norm(self):
        from model.layers import RMSNorm
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == x.shape
        # Check RMS is approximately 1
        rms = out.pow(2).mean(-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=0.1, rtol=0.1)
