# X1 — A ~91M Parameter Language Model From Scratch

X1 is a causal language model with **~91.6 million parameters**, built entirely from scratch in PyTorch. It uses a modern LLaMA-style architecture and includes a custom BPE tokenizer, full training pipeline, and GGUF export for deployment with llama.cpp.

---

## Architecture

| Hyperparameter          | Value              |
|-------------------------|--------------------|
| Parameters              | **~91.6M**         |
| Hidden size             | 640                |
| Transformer layers      | 14                 |
| Attention heads         | 10                 |
| Head dimension          | 64                 |
| FFN intermediate size   | 1792 (SwiGLU)      |
| Vocabulary size         | 32,000             |
| Max sequence length     | 2,048              |
| Positional encoding     | RoPE (θ=10,000)    |
| Normalization           | RMSNorm            |
| Activation              | SiLU (SwiGLU gate) |
| Weight tying            | Yes (embed ↔ head) |

### Parameter Breakdown

```
Token embedding:      32,000 × 640      = 20,480,000
Per layer (×14):
  q/k/v/o projections:  4 × 640×640    =  1,638,400
  gate/up/down (FFN):   3 × 640×1792   =  3,440,640
  2× RMSNorm weights:   2 × 640        =      1,280
  Subtotal per layer:                  =  5,080,320
14 layers:             14 × 5,080,320  = 71,124,480
Final RMSNorm:                         =        640
LM head (tied):                        =          0
─────────────────────────────────────────────────────
Total unique params:                   ≈ 91,605,120
```

---

## Project Layout

```
X1/
├── config.json                 # Default model hyperparameters
├── requirements.txt
├── setup.py
│
├── model/
│   ├── config.py               # X1Config dataclass
│   ├── layers.py               # RMSNorm, RoPE, Attention, SwiGLU MLP, Decoder layer
│   └── model.py                # X1Model, X1ForCausalLM, save/load
│
├── tokenizer/
│   ├── bpe_tokenizer.py        # Custom byte-level BPE tokenizer
│   └── train_tokenizer.py      # CLI to train the tokenizer
│
├── data/
│   └── dataset.py              # TextDataset, PackedDataset (efficient, no padding)
│
├── training/
│   ├── trainer.py              # X1Trainer with FP16, grad checkpointing, cosine LR
│   └── train.py                # Main training entry point
│
├── inference/
│   └── generate.py             # X1Generator: temperature, top-k, top-p, beam search
│
├── scripts/
│   ├── convert_to_gguf.py      # Export model to GGUF for llama.cpp
│   ├── eval_perplexity.py      # Compute perplexity on any text dataset
│   └── count_params.py         # Print detailed parameter breakdown
│
└── tests/
    ├── test_model.py
    ├── test_tokenizer.py
    └── test_training.py
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
# Or install as a package:
pip install -e .
```

### 2. Train the tokenizer

Train a 32k-vocab BPE tokenizer on your corpus:

```bash
# From a local text file:
python -m tokenizer.train_tokenizer \
    --input  data/my_corpus.txt \
    --output tokenizer/ \
    --vocab-size 32000

# From a HuggingFace dataset:
python -m tokenizer.train_tokenizer \
    --hf-dataset wikitext \
    --hf-split   train \
    --output     tokenizer/ \
    --vocab-size 32000

# Verify the tokenizer:
python -m tokenizer.train_tokenizer --input data/sample.txt --output tokenizer/ --vocab-size 32000 --test
```

The tokenizer file is saved to `tokenizer/tokenizer.json`.

### 3. Train the model

```bash
# Train on a local text file (recommended for first run):
python -m training.train \
    --data      data/corpus.txt \
    --tokenizer tokenizer/ \
    --output    checkpoints/x1 \
    --batch-size 4 \
    --grad-accum 8 \
    --max-steps  100000 \
    --fp16

# Train on a HuggingFace dataset (e.g. wikitext-2):
python -m training.train \
    --hf-dataset wikitext \
    --hf-split   train \
    --eval-split validation \
    --tokenizer  tokenizer/ \
    --output     checkpoints/x1

# Resume from a checkpoint:
python -m training.train \
    --data      data/corpus.txt \
    --tokenizer tokenizer/ \
    --output    checkpoints/x1 \
    --resume    checkpoints/x1/step_10000
```

Training logs (loss, LR, tokens/sec) go to `checkpoints/x1/logs/` for TensorBoard:
```bash
tensorboard --logdir checkpoints/x1/logs
```

### 4. Generate text

```bash
# Interactive mode:
python -m inference.generate \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/

# Single prompt:
python -m inference.generate \
    --model         checkpoints/x1/best \
    --tokenizer     tokenizer/ \
    --prompt        "Once upon a time" \
    --max-new-tokens 200 \
    --temperature   0.8 \
    --top-p         0.9

# Greedy decoding:
python -m inference.generate \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/ \
    --prompt    "The capital of France is" \
    --greedy
```

Python API:
```python
from inference import X1Generator

gen = X1Generator.from_pretrained("checkpoints/x1/best", "tokenizer/")
text = gen.generate(
    "The future of AI is",
    max_new_tokens=200,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.1,
)
print(text)
```

### 5. Convert to GGUF (for llama.cpp, Ollama, LM Studio)

```bash
# FP16 (recommended quality, ~175 MB):
python -m scripts.convert_to_gguf \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/ \
    --output    x1-91m-f16.gguf \
    --dtype     f16

# Q8_0 (best size/quality tradeoff, ~88 MB):
python -m scripts.convert_to_gguf \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/ \
    --output    x1-91m-q8.gguf \
    --dtype     q8_0

# Q4_0 (smallest, ~44 MB):
python -m scripts.convert_to_gguf \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/ \
    --output    x1-91m-q4.gguf \
    --dtype     q4_0

# Run with llama.cpp:
./llama-cli -m x1-91m-q8.gguf -p "Once upon a time" -n 200

# Or with Ollama (create a Modelfile):
echo 'FROM x1-91m-q8.gguf' > Modelfile
ollama create x1 -f Modelfile
ollama run x1
```

### 6. Evaluate perplexity

```bash
python -m scripts.eval_perplexity \
    --model     checkpoints/x1/best \
    --tokenizer tokenizer/ \
    --data      data/eval.txt

# Or on a HF dataset:
python -m scripts.eval_perplexity \
    --model      checkpoints/x1/best \
    --tokenizer  tokenizer/ \
    --hf-dataset wikitext \
    --hf-split   test
```

### 7. Count parameters

```bash
python -m scripts.count_params
# Custom config:
python -m scripts.count_params --hidden 768 --layers 16 --heads 12 --intermediate 2048
```

---

## Training on a GTX 1080 (8 GB VRAM)

The default training configuration is tuned for an 8 GB GPU:

| Setting                    | Value   | Why                                             |
|----------------------------|---------|-------------------------------------------------|
| `--batch-size`             | 4       | Fits in 8 GB with grad checkpointing + FP16     |
| `--grad-accum`             | 8       | Effective batch = 32 sequences                  |
| `--fp16`                   | on      | Halves memory usage vs FP32                     |
| `--grad-ckpt`              | on      | Recomputes activations (saves ~50% activation memory) |
| `--seq-len`                | 2048    | Full context window                             |
| Effective tokens/step      | 65,536  | 32 seq × 2048 tokens                           |

**Expected VRAM usage:** ~6–7 GB with the above settings.

**Estimated throughput on a 1080:**
- ~2,500–4,000 tokens/second (FP16, grad checkpointing)
- 100,000 steps × 65,536 tokens/step = ~6.5B tokens trained

**Tips for limited VRAM:**
```bash
# Reduce batch size if you get OOM:
python -m training.train --batch-size 2 --grad-accum 16  # same effective batch

# Reduce sequence length:
python -m training.train --seq-len 1024 --batch-size 8 --grad-accum 4

# Use torch.compile for higher throughput (longer startup time):
python -m training.train --compile
```

**For Ampere+ GPUs (RTX 3080/3090/4090, A100):**
```bash
# BF16 is more stable than FP16 on these GPUs:
python -m training.train --bf16 --batch-size 8 --grad-accum 4
```

---

## Training Data Recommendations

For a useful ~91M model, train on at least 1–10B tokens. Good public datasets:

| Dataset                | Size    | HF Name                          |
|------------------------|---------|----------------------------------|
| WikiText-103           | 515 MB  | `wikitext`                       |
| OpenWebText            | 40 GB   | `Skylion007/openwebtext`         |
| The Pile (subset)      | 825 GB  | `EleutherAI/pile`                |
| RedPajama (subset)     | 1.2 TB  | `togethercomputer/RedPajama-Data-1T` |
| TinyStories            | 2.1 GB  | `roneneldan/TinyStories`         |
| FineWeb (subset)       | varies  | `HuggingFaceFW/fineweb`          |

For a quick experiment, TinyStories works well with this model size.

---

## Python API Reference

### Model

```python
from model import X1ForCausalLM, X1Config

# Create from scratch
config = X1Config()  # default 91.6M params
model = X1ForCausalLM(config)

# Forward pass
import torch
input_ids = torch.randint(0, 32000, (1, 128))
output = model(input_ids=input_ids)
print(output.logits.shape)  # (1, 128, 32000)

# With loss
labels = input_ids.clone()
output = model(input_ids=input_ids, labels=labels)
print(output.loss)          # cross-entropy loss

# Save / load
model.save_pretrained("my_model/")
model = X1ForCausalLM.from_pretrained("my_model/")
```

### Tokenizer

```python
from tokenizer import X1Tokenizer
from tokenizer.bpe_tokenizer import train_bpe

# Train
tokenizer = train_bpe(["your", "training", "texts", ...], vocab_size=32000)
tokenizer.save("tokenizer/")

# Load and use
tokenizer = X1Tokenizer.load("tokenizer/")
ids = tokenizer.encode("Hello, world!", add_bos=True, add_eos=True)
text = tokenizer.decode(ids, skip_special_tokens=True)

# Batch encode with padding
ids, masks = tokenizer.encode_batch(["Hello", "World!"], pad=True)
```

### Generator

```python
from inference import X1Generator

gen = X1Generator.from_pretrained("checkpoints/x1/best", "tokenizer/")

# Standard generation
text = gen.generate("The quick brown fox", max_new_tokens=100, temperature=0.8)

# Streaming
gen.generate("Tell me a story:", stream=True, max_new_tokens=500)

# Beam search (deterministic, high quality)
text = gen.generate("The capital of", num_beams=5, max_new_tokens=20)
```

---

## Running Tests

```bash
# Install test deps
pip install pytest

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_model.py -v
pytest tests/test_tokenizer.py -v
pytest tests/test_training.py -v
```

---

## Fine-tuning

To fine-tune a pre-trained X1 model:

```bash
python -m training.train \
    --data          data/finetune_data.txt \
    --tokenizer     tokenizer/ \
    --model         checkpoints/x1/best \  # <-- load pretrained weights
    --output        checkpoints/x1-finetuned \
    --lr            1e-5 \                 # lower LR for fine-tuning
    --max-steps     10000 \
    --warmup        500 \
    --no-grad-ckpt                         # optional: disable for faster finetune
```

---

## GGUF Quantization Comparison

| Format | Size (91M model) | Quality     | Recommended for        |
|--------|-----------------|-------------|------------------------|
| F32    | ~350 MB         | Lossless    | Reference / debugging  |
| F16    | ~175 MB         | Lossless*   | Standard inference     |
| Q8_0   | ~88 MB          | Near-lossless | Best default choice  |
| Q4_0   | ~44 MB          | Good        | Memory-constrained     |

> *F16 has slightly reduced numerical precision vs F32, but in practice identical quality.

---

## Extending X1

### Change model size

Edit `config.json` or pass a custom `X1Config`:

```python
# ~40M params
small = X1Config(hidden_size=512, num_hidden_layers=8, num_attention_heads=8, intermediate_size=1344)

# ~185M params
medium = X1Config(hidden_size=896, num_hidden_layers=16, num_attention_heads=14, intermediate_size=2560)

# ~340M params
large = X1Config(hidden_size=1024, num_hidden_layers=22, num_attention_heads=16, intermediate_size=2816)
```

### Add Grouped Query Attention (GQA)

```python
# 10 query heads, 2 KV heads (5x KV memory reduction)
config = X1Config(num_attention_heads=10, num_key_value_heads=2)
```

### Longer context

```python
config = X1Config(max_position_embeddings=4096)
```

### Custom special tokens

```python
from tokenizer.bpe_tokenizer import train_bpe, SPECIAL_TOKENS

custom_special = {**SPECIAL_TOKENS, "<user>": 8, "<assistant>": 9}
tokenizer = train_bpe(texts, vocab_size=32000, special_tokens=custom_special)
```

---

## License

MIT
