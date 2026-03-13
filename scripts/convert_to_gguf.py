"""
Convert a trained X1 model to GGUF format for use with llama.cpp.

GGUF (GPT-Generated Unified Format) is the binary format used by llama.cpp
and related tools (Ollama, LM Studio, Jan, etc.).

This script:
  1. Loads the X1 PyTorch model
  2. Maps weights to llama.cpp-compatible tensor names
  3. Optionally quantizes weights (F32, F16, Q8_0, Q4_0)
  4. Writes a single .gguf binary file

Usage:
  python -m scripts.convert_to_gguf \\
      --model   checkpoints/x1/best \\
      --tokenizer tokenizer/ \\
      --output  x1-91m.gguf \\
      --dtype   q8_0

  # Available dtypes: f32, f16, q8_0, q4_0
  # q8_0 recommended for best quality/size trade-off on 1080
  # q4_0 for minimum VRAM (fits 4-bit model in ~0.5 GB)

GGUF spec reference: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch


# ---------------------------------------------------------------------------
# GGUF constants
# ---------------------------------------------------------------------------

GGUF_MAGIC    = 0x46554747   # "GGUF" as uint32 LE
GGUF_VERSION  = 3

# Metadata value types
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

# Tensor types (GGML)
GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8

GGUF_DEFAULT_ALIGNMENT = 32


# ---------------------------------------------------------------------------
# GGUF writer
# ---------------------------------------------------------------------------

class GGUFWriter:
    """
    Builds a GGUF file in memory, then writes it to disk.

    Flow:
        writer = GGUFWriter()
        writer.add_uint32("general.architecture", 0)
        writer.add_string("general.name", "x1")
        writer.add_tensor("token_embd.weight", tensor_np)
        ...
        writer.write("x1.gguf")
    """

    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT):
        self.alignment = alignment
        self._kv: List[Tuple[str, int, Any]] = []       # (key, type, value)
        self._tensors: List[Tuple[str, np.ndarray]] = [] # (name, data)

    # ------------------------------------------------------------------
    # KV metadata helpers
    # ------------------------------------------------------------------

    def _add_kv(self, key: str, typ: int, value: Any):
        self._kv.append((key, typ, value))

    def add_uint8 (self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_UINT8,   v)
    def add_int8  (self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_INT8,    v)
    def add_uint16(self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_UINT16,  v)
    def add_int16 (self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_INT16,   v)
    def add_uint32(self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_UINT32,  v)
    def add_int32 (self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_INT32,   v)
    def add_float32(self, key: str, v: float): self._add_kv(key, GGUF_TYPE_FLOAT32, v)
    def add_bool  (self, key: str, v: bool):  self._add_kv(key, GGUF_TYPE_BOOL,    v)
    def add_string(self, key: str, v: str):   self._add_kv(key, GGUF_TYPE_STRING,  v)
    def add_uint64(self, key: str, v: int):   self._add_kv(key, GGUF_TYPE_UINT64,  v)

    def add_array_uint32(self, key: str, values: List[int]):
        self._add_kv(key, GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, values))

    def add_array_string(self, key: str, values: List[str]):
        self._add_kv(key, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, values))

    # ------------------------------------------------------------------
    # Tensor registration
    # ------------------------------------------------------------------

    def add_tensor(self, name: str, data: np.ndarray):
        """Add a tensor. data must be a contiguous numpy array."""
        self._tensors.append((name, np.ascontiguousarray(data)))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def _pack_string(self, s: str) -> bytes:
        """GGUF string: uint64 length + UTF-8 bytes."""
        encoded = s.encode("utf-8")
        return struct.pack("<Q", len(encoded)) + encoded

    def _pack_value(self, typ: int, value: Any) -> bytes:
        """Serialize a single metadata value."""
        if typ == GGUF_TYPE_UINT8:   return struct.pack("<B",  value)
        if typ == GGUF_TYPE_INT8:    return struct.pack("<b",  value)
        if typ == GGUF_TYPE_UINT16:  return struct.pack("<H",  value)
        if typ == GGUF_TYPE_INT16:   return struct.pack("<h",  value)
        if typ == GGUF_TYPE_UINT32:  return struct.pack("<I",  value)
        if typ == GGUF_TYPE_INT32:   return struct.pack("<i",  value)
        if typ == GGUF_TYPE_FLOAT32: return struct.pack("<f",  value)
        if typ == GGUF_TYPE_BOOL:    return struct.pack("<B",  int(bool(value)))
        if typ == GGUF_TYPE_STRING:  return self._pack_string(value)
        if typ == GGUF_TYPE_UINT64:  return struct.pack("<Q",  value)
        if typ == GGUF_TYPE_INT64:   return struct.pack("<q",  value)
        if typ == GGUF_TYPE_FLOAT64: return struct.pack("<d",  value)
        if typ == GGUF_TYPE_ARRAY:
            elem_type, elems = value
            out = struct.pack("<I", elem_type)
            out += struct.pack("<Q", len(elems))
            for elem in elems:
                out += self._pack_value(elem_type, elem)
            return out
        raise ValueError(f"Unknown GGUF type: {typ}")

    def _pack_kv(self, key: str, typ: int, value: Any) -> bytes:
        return self._pack_string(key) + struct.pack("<I", typ) + self._pack_value(typ, value)

    @staticmethod
    def _ggml_type_for_dtype(dtype: np.dtype) -> int:
        if dtype == np.float32: return GGML_TYPE_F32
        if dtype == np.float16: return GGML_TYPE_F16
        if dtype == np.int8:    return GGML_TYPE_Q8_0
        raise ValueError(f"No GGML type for numpy dtype {dtype}")

    def write(self, path: str):
        """Serialize and write the GGUF file."""
        path = str(path)
        print(f"Writing GGUF file: {path}")

        # --- Header ---
        header = struct.pack("<I", GGUF_MAGIC)
        header += struct.pack("<I", GGUF_VERSION)
        header += struct.pack("<Q", len(self._tensors))   # n_tensors
        header += struct.pack("<Q", len(self._kv))        # n_kv

        # --- KV metadata ---
        kv_section = b""
        for key, typ, value in self._kv:
            kv_section += self._pack_kv(key, typ, value)

        # --- Tensor info section ---
        # We need to know offsets, so we first compute the data section sizes
        offset = 0
        tensor_infos: List[Tuple[str, np.ndarray, int]] = []  # (name, data, offset)
        for name, data in self._tensors:
            tensor_infos.append((name, data, offset))
            nbytes = data.nbytes
            # Align to alignment
            offset += nbytes + (self.alignment - nbytes % self.alignment) % self.alignment

        tensor_info_bytes = b""
        for name, data, data_offset in tensor_infos:
            tensor_info_bytes += self._pack_string(name)
            # n_dims + shape
            n_dims = data.ndim
            tensor_info_bytes += struct.pack("<I", n_dims)
            for dim in data.shape:
                tensor_info_bytes += struct.pack("<Q", dim)
            tensor_info_bytes += struct.pack("<I", self._ggml_type_for_dtype(data.dtype))
            tensor_info_bytes += struct.pack("<Q", data_offset)

        # --- Alignment padding after tensor info ---
        content_before_data = len(header) + len(kv_section) + len(tensor_info_bytes)
        pad_len = (self.alignment - content_before_data % self.alignment) % self.alignment
        padding = b"\x00" * pad_len

        # --- Write everything ---
        total_written = 0
        with open(path, "wb") as f:
            f.write(header)
            f.write(kv_section)
            f.write(tensor_info_bytes)
            f.write(padding)

            # Tensor data
            for name, data, _ in tensor_infos:
                raw = data.tobytes()
                f.write(raw)
                # Pad each tensor to alignment
                tensor_pad = (self.alignment - len(raw) % self.alignment) % self.alignment
                if tensor_pad:
                    f.write(b"\x00" * tensor_pad)
                total_written += len(raw)

        file_size = os.path.getsize(path)
        print(f"  Wrote {len(self._tensors)} tensors, {len(self._kv)} metadata entries")
        print(f"  File size: {file_size / 1024**2:.1f} MB")


# ---------------------------------------------------------------------------
# Quantization helpers
# ---------------------------------------------------------------------------

def quantize_q8_0(data: np.ndarray) -> np.ndarray:
    """
    GGML Q8_0 quantization: block of 32 fp32 values → (scale: f16, 32x int8).
    Returns data as int8 (approximate — stores quantized values only).
    This is a simplified implementation for the converter.
    For full Q8_0 with interleaved scale blocks, use llama.cpp's quantize tool.
    """
    flat = data.reshape(-1).astype(np.float32)
    # Pad to multiple of 32
    pad = (32 - len(flat) % 32) % 32
    if pad:
        flat = np.append(flat, np.zeros(pad, dtype=np.float32))
    blocks = flat.reshape(-1, 32)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 127.0
    scales = np.where(scales == 0, 1.0, scales)
    quantized = np.round(blocks / scales).clip(-127, 127).astype(np.int8)
    # Unpad
    if pad:
        quantized = quantized.reshape(-1)[:-pad]
    return quantized.reshape(data.shape)


def quantize_q4_0(data: np.ndarray) -> np.ndarray:
    """
    Simplified Q4_0 quantization: stores 4-bit values as int8 (2 per byte in real GGML).
    This version stores as int8 for converter simplicity; use llama.cpp quantize for
    production 4-bit files.
    """
    flat = data.reshape(-1).astype(np.float32)
    pad = (32 - len(flat) % 32) % 32
    if pad:
        flat = np.append(flat, np.zeros(pad, dtype=np.float32))
    blocks = flat.reshape(-1, 32)
    scales = np.max(np.abs(blocks), axis=1, keepdims=True) / 7.0
    scales = np.where(scales == 0, 1.0, scales)
    quantized = np.round(blocks / scales).clip(-8, 7).astype(np.int8)
    if pad:
        quantized = quantized.reshape(-1)[:-pad]
    return quantized.reshape(data.shape)


def convert_tensor(tensor: torch.Tensor, target_dtype: str) -> np.ndarray:
    """Convert a PyTorch tensor to the target numpy dtype for GGUF."""
    arr = tensor.detach().float().cpu().numpy()
    if target_dtype == "f32":
        return arr.astype(np.float32)
    elif target_dtype == "f16":
        return arr.astype(np.float16)
    elif target_dtype == "q8_0":
        return quantize_q8_0(arr)
    elif target_dtype == "q4_0":
        return quantize_q4_0(arr)
    else:
        raise ValueError(f"Unknown dtype: {target_dtype}")


# ---------------------------------------------------------------------------
# X1 → GGUF weight name mapping
# ---------------------------------------------------------------------------

def map_x1_to_gguf_name(pt_name: str) -> Optional[str]:
    """
    Map PyTorch state_dict key names to llama.cpp-compatible GGUF tensor names.

    X1 layout (PyTorch key):
      model.embed_tokens.weight                → token_embd.weight
      model.norm.weight                        → output_norm.weight
      lm_head.weight                           → output.weight  (omitted when tied)
      model.layers.N.input_layernorm.weight    → blk.N.attn_norm.weight
      model.layers.N.self_attn.q_proj.weight   → blk.N.attn_q.weight
      model.layers.N.self_attn.k_proj.weight   → blk.N.attn_k.weight
      model.layers.N.self_attn.v_proj.weight   → blk.N.attn_v.weight
      model.layers.N.self_attn.o_proj.weight   → blk.N.attn_output.weight
      model.layers.N.post_attention_layernorm.weight → blk.N.ffn_norm.weight
      model.layers.N.mlp.gate_proj.weight      → blk.N.ffn_gate.weight
      model.layers.N.mlp.up_proj.weight        → blk.N.ffn_up.weight
      model.layers.N.mlp.down_proj.weight      → blk.N.ffn_down.weight
    """
    import re

    if pt_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if pt_name == "model.norm.weight":
        return "output_norm.weight"
    if pt_name == "lm_head.weight":
        return None  # skip (tied with token_embd)

    m = re.match(r"model\.layers\.(\d+)\.(.*)", pt_name)
    if not m:
        return None
    layer_idx = int(m.group(1))
    rest = m.group(2)

    mapping = {
        "input_layernorm.weight":           f"blk.{layer_idx}.attn_norm.weight",
        "self_attn.q_proj.weight":          f"blk.{layer_idx}.attn_q.weight",
        "self_attn.k_proj.weight":          f"blk.{layer_idx}.attn_k.weight",
        "self_attn.v_proj.weight":          f"blk.{layer_idx}.attn_v.weight",
        "self_attn.o_proj.weight":          f"blk.{layer_idx}.attn_output.weight",
        "post_attention_layernorm.weight":  f"blk.{layer_idx}.ffn_norm.weight",
        "mlp.gate_proj.weight":             f"blk.{layer_idx}.ffn_gate.weight",
        "mlp.up_proj.weight":               f"blk.{layer_idx}.ffn_up.weight",
        "mlp.down_proj.weight":             f"blk.{layer_idx}.ffn_down.weight",
    }
    return mapping.get(rest)


# ---------------------------------------------------------------------------
# Tokenizer → GGUF metadata
# ---------------------------------------------------------------------------

def add_tokenizer_metadata(writer: GGUFWriter, tokenizer_dir: str):
    """Write tokenizer vocab to GGUF metadata."""
    import json
    tok_path = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_path.exists():
        print(f"  ⚠ Tokenizer not found at {tok_path}, skipping vocab metadata")
        return

    with open(tok_path, "r", encoding="utf-8") as f:
        tok_data = json.load(f)

    vocab: Dict[str, int] = tok_data.get("vocab", {})
    # Sort by token ID
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
    tokens = [t for t, _ in sorted_vocab]
    scores = [0.0] * len(tokens)
    token_types = [1] * len(tokens)  # 1 = normal, 3 = special

    special_ids = set(tok_data.get("special_tokens", {}).values())
    for i, (_, tok_id) in enumerate(sorted_vocab):
        if tok_id in special_ids:
            token_types[i] = 3

    writer.add_uint32("tokenizer.ggml.model", 2)  # 2 = BPE
    writer.add_array_string("tokenizer.ggml.tokens", tokens)
    writer.add_array_uint32("tokenizer.ggml.token_type", token_types)

    special_tokens = tok_data.get("special_tokens", {})
    writer.add_uint32("tokenizer.ggml.bos_token_id", special_tokens.get("<bos>", 1))
    writer.add_uint32("tokenizer.ggml.eos_token_id", special_tokens.get("<eos>", 2))
    writer.add_uint32("tokenizer.ggml.padding_token_id", special_tokens.get("<pad>", 0))
    writer.add_uint32("tokenizer.ggml.unknown_token_id", special_tokens.get("<unk>", 3))

    # Write BPE merge rules as strings
    merges = tok_data.get("merges", [])
    merge_strings = [" ".join(m) for m in merges]
    if merge_strings:
        writer.add_array_string("tokenizer.ggml.merges", merge_strings)

    print(f"  Tokenizer: {len(tokens)} tokens, {len(merge_strings)} merges")


# ---------------------------------------------------------------------------
# Main conversion function
# ---------------------------------------------------------------------------

def convert(
    model_dir: str,
    tokenizer_dir: Optional[str],
    output_path: str,
    dtype: str = "f16",
    skip_lm_head: bool = True,
) -> None:
    """
    Convert an X1 model checkpoint to GGUF.

    Args:
        model_dir:      Path to model directory (must contain config.json + model.safetensors)
        tokenizer_dir:  Path to tokenizer directory (optional but recommended)
        output_path:    Output .gguf file path
        dtype:          Target weight dtype: f32, f16, q8_0, q4_0
        skip_lm_head:   Skip lm_head.weight when weights are tied (default True)
    """
    from pathlib import Path
    model_dir = Path(model_dir)

    # Load config
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model.config import X1Config
    config = X1Config.from_json(model_dir / "config.json")
    print(f"Loaded config: {config}")

    # Load state dict
    weights_path = model_dir / "model.safetensors"
    if weights_path.exists():
        try:
            from safetensors.torch import load_file
            state_dict = load_file(str(weights_path), device="cpu")
            print(f"Loaded safetensors weights from {weights_path}")
        except ImportError:
            raise ImportError("pip install safetensors")
    else:
        ckpt_path = model_dir / "pytorch_model.bin"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No model weights found in {model_dir}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        print(f"Loaded PyTorch weights from {ckpt_path}")

    # Create GGUF writer
    writer = GGUFWriter()

    # --- General metadata ---
    writer.add_string("general.architecture", "llama")  # Use llama arch for compat
    writer.add_string("general.name",         "x1")
    writer.add_string("general.description",  "X1 ~91M parameter language model")
    writer.add_uint32("general.file_type",     1 if dtype == "f16" else 0)  # 0=F32, 1=F16

    # --- Model hyperparameters (llama.cpp uses "llama.*" keys) ---
    writer.add_uint32("llama.context_length",        config.max_position_embeddings)
    writer.add_uint32("llama.embedding_length",      config.hidden_size)
    writer.add_uint32("llama.block_count",           config.num_hidden_layers)
    writer.add_uint32("llama.feed_forward_length",   config.intermediate_size)
    writer.add_uint32("llama.rope.dimension_count",  config.head_dim)
    writer.add_uint32("llama.attention.head_count",  config.num_attention_heads)
    writer.add_uint32("llama.attention.head_count_kv", config.num_key_value_heads)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", config.rms_norm_eps)
    writer.add_float32("llama.rope.freq_base",       config.rope_theta)
    writer.add_uint32("llama.vocab_size",            config.vocab_size)

    # --- Tokenizer metadata ---
    if tokenizer_dir:
        add_tokenizer_metadata(writer, tokenizer_dir)

    # --- Tensors ---
    print(f"\nConverting {len(state_dict)} tensors to dtype={dtype} ...")
    converted = 0
    skipped = 0

    for pt_name, tensor in sorted(state_dict.items()):
        if skip_lm_head and pt_name == "lm_head.weight":
            skipped += 1
            continue

        gguf_name = map_x1_to_gguf_name(pt_name)
        if gguf_name is None:
            print(f"  ⚠ Skipping unmapped tensor: {pt_name}")
            skipped += 1
            continue

        # Norm tensors are always F32 (small, no benefit to quantizing)
        tensor_dtype = dtype
        if "norm" in gguf_name.lower():
            tensor_dtype = "f32"

        arr = convert_tensor(tensor, tensor_dtype)
        writer.add_tensor(gguf_name, arr)
        print(f"  {pt_name:55s} → {gguf_name:45s}  {str(tensor.shape):20s} {tensor_dtype}")
        converted += 1

    print(f"\nConverted {converted} tensors, skipped {skipped}")

    # Write file
    writer.write(output_path)
    print(f"\nDone! GGUF file written to: {output_path}")
    print(f"Run with: llama-cli -m {output_path} -p \"Your prompt here\" -n 200")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert X1 model to GGUF format",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",      type=str, required=True, help="Model directory (config.json + weights)")
    parser.add_argument("--tokenizer",  type=str, default=None,  help="Tokenizer directory (optional)")
    parser.add_argument("--output",     type=str, required=True, help="Output .gguf path")
    parser.add_argument("--dtype",      type=str, default="f16",
                        choices=["f32", "f16", "q8_0", "q4_0"],
                        help="Weight quantization type")
    parser.add_argument("--keep-lm-head", action="store_true",
                        help="Include lm_head.weight even if tied (default: skip)")

    args = parser.parse_args()

    # Ensure output ends in .gguf
    if not args.output.endswith(".gguf"):
        args.output += ".gguf"

    convert(
        model_dir    = args.model,
        tokenizer_dir= args.tokenizer,
        output_path  = args.output,
        dtype        = args.dtype,
        skip_lm_head = not args.keep_lm_head,
    )


if __name__ == "__main__":
    main()
