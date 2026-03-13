"""
X1 Trainer — optimized for GTX 1080 (8 GB VRAM) and above.

Key optimizations for 8 GB VRAM:
  ✓ Mixed precision (FP16) via torch.autocast + GradScaler
  ✓ Gradient checkpointing (halves activation memory)
  ✓ Gradient accumulation (simulate large batches with small physical batches)
  ✓ torch.compile (PyTorch 2.x — huge speedup on modern GPUs)
  ✓ Fused AdamW (if available)
  ✓ Cosine LR schedule with linear warmup
  ✓ Gradient clipping
  ✓ Automatic mixed precision detection
  ✓ TensorBoard logging
  ✓ Checkpoint save/resume
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainingConfig:
    """All hyperparameters for training X1."""

    # --- Directories ---
    output_dir: str = "checkpoints/x1"
    tokenizer_dir: str = "tokenizer/"
    data_dir: str = "data/"

    # --- Data ---
    max_seq_len: int = 2048
    batch_size: int = 4          # physical batch size per GPU step (fits in 8 GB with grad_ckpt)
    grad_accum_steps: int = 8    # effective batch = batch_size * grad_accum_steps = 32

    # --- Optimizer ---
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eps: float = 1e-8

    # --- LR schedule ---
    warmup_steps: int = 2000
    max_steps: int = 100_000
    lr_decay: str = "cosine"     # "cosine" | "linear" | "constant"
    min_lr_ratio: float = 0.1    # min_lr = learning_rate * min_lr_ratio

    # --- Mixed precision ---
    fp16: bool = True            # Use FP16 (requires CUDA). Disable for CPU.
    bf16: bool = False           # Use BF16 instead (better on Ampere+). Overrides fp16.

    # --- Memory saving ---
    gradient_checkpointing: bool = True
    compile_model: bool = False  # torch.compile — great for throughput, off by default (longer startup)

    # --- Checkpointing ---
    save_every: int = 1000       # save checkpoint every N steps
    keep_last_n_checkpoints: int = 3
    resume_from: Optional[str] = None  # path to checkpoint dir to resume from

    # --- Logging ---
    log_every: int = 10
    eval_every: int = 500
    use_tensorboard: bool = True
    project_name: str = "x1-pretraining"  # wandb project name (if wandb installed)

    # --- Reproducibility ---
    seed: int = 42
    num_workers: int = 4

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps

    @property
    def dtype(self) -> torch.dtype:
        if self.bf16:
            return torch.bfloat16
        if self.fp16:
            return torch.float16
        return torch.float32

    def __post_init__(self):
        if self.bf16:
            self.fp16 = False


# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------

def get_lr(step: int, config: TrainingConfig) -> float:
    """Compute the learning rate at `step` using cosine decay with warmup."""
    # Linear warmup
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    # Past max_steps: minimum LR
    if step >= config.max_steps:
        return config.learning_rate * config.min_lr_ratio

    # Cosine decay
    if config.lr_decay == "cosine":
        progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return config.learning_rate * (config.min_lr_ratio + (1 - config.min_lr_ratio) * coeff)
    elif config.lr_decay == "linear":
        progress = (step - config.warmup_steps) / (config.max_steps - config.warmup_steps)
        return config.learning_rate * (1 - (1 - config.min_lr_ratio) * progress)
    else:  # constant
        return config.learning_rate


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class X1Trainer:
    """
    Training loop for X1ForCausalLM.

    Example
    -------
    from model import X1ForCausalLM, X1Config
    from training import X1Trainer, TrainingConfig

    model = X1ForCausalLM(X1Config())
    cfg = TrainingConfig(batch_size=4, grad_accum_steps=8, max_steps=50000)
    trainer = X1Trainer(model, train_loader, eval_loader, cfg)
    trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader],
        config: TrainingConfig,
    ):
        self.config = config
        self.train_loader = train_loader
        self.eval_loader = eval_loader

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Training on: {self.device}")
        if self.device.type == "cuda":
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"  VRAM: {total_mem:.1f} GB")
            if total_mem < 9:
                print("  ⚠ Less than 9 GB VRAM detected — recommend keeping batch_size=4 with grad_accum=8")

        # Determine precision
        self.use_amp = config.fp16 or config.bf16
        if config.bf16 and not torch.cuda.is_bf16_supported():
            print("  ⚠ BF16 not supported on this GPU, falling back to FP16")
            self.use_amp = True
            config.bf16 = False
            config.fp16 = True
        self.amp_dtype = config.dtype

        # Model setup
        self.model = model.to(self.device)

        if config.gradient_checkpointing:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()
                print("  Gradient checkpointing: enabled")

        if config.compile_model and hasattr(torch, "compile"):
            print("  Compiling model (this takes ~60s on first run)...")
            self.model = torch.compile(self.model)

        # Optimizer — use fused AdamW if available (faster on CUDA)
        try:
            self.optimizer = AdamW(
                self._get_param_groups(),
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                eps=config.eps,
                fused=(self.device.type == "cuda"),
            )
            print("  Using fused AdamW")
        except TypeError:
            self.optimizer = AdamW(
                self._get_param_groups(),
                lr=config.learning_rate,
                betas=(config.beta1, config.beta2),
                eps=config.eps,
            )

        # GradScaler for FP16
        self.scaler = GradScaler(enabled=(config.fp16 and not config.bf16))

        # State
        self.global_step = 0
        self.best_eval_loss = float("inf")

        # Logging
        self.writer = None
        if config.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                log_dir = Path(config.output_dir) / "logs"
                self.writer = SummaryWriter(str(log_dir))
                print(f"  TensorBoard logs: {log_dir}")
            except ImportError:
                print("  TensorBoard not available (pip install tensorboard)")

        # Wandb (optional)
        self._wandb = None
        try:
            import wandb
            if wandb.api.api_key:
                wandb.init(project=config.project_name, config=vars(config))
                self._wandb = wandb
        except Exception:
            pass

        # Resume
        if config.resume_from:
            self._load_checkpoint(config.resume_from)

        os.makedirs(config.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Param groups — no weight decay on biases / norms / embeddings
    # ------------------------------------------------------------------

    def _get_param_groups(self) -> List[dict]:
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if (
                name.endswith(".bias")
                or "norm" in name.lower()
                or "embed" in name.lower()
            ):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        return [
            {"params": decay_params,    "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    # ------------------------------------------------------------------
    # Core training step
    # ------------------------------------------------------------------

    def _forward_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels    = batch["labels"].to(self.device, non_blocking=True)
        attention_mask = batch.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device, non_blocking=True)

        with torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            output = self.model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
            loss = output.loss / self.config.grad_accum_steps

        return loss

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self):
        """Run the full training loop."""
        print(f"\nStarting training for {self.config.max_steps} steps")
        print(f"  Effective batch size: {self.config.effective_batch_size}")
        print(f"  Physical batch: {self.config.batch_size} × {self.config.grad_accum_steps} accum steps\n")

        self.model.train()
        torch.manual_seed(self.config.seed)

        data_iter = iter(self.train_loader)
        accumulated_loss = 0.0
        t0 = time.perf_counter()

        while self.global_step < self.config.max_steps:
            # Update LR
            lr = get_lr(self.global_step, self.config)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            # Gradient accumulation loop
            self.optimizer.zero_grad(set_to_none=True)
            for micro_step in range(self.config.grad_accum_steps):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                loss = self._forward_step(batch)
                accumulated_loss += loss.item()

                if self.use_amp and not self.config.bf16:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

            # Gradient clipping + optimizer step
            if self.use_amp and not self.config.bf16:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
                self.optimizer.step()

            self.global_step += 1

            # ----------------------------------------------------------
            # Logging
            # ----------------------------------------------------------
            if self.global_step % self.config.log_every == 0:
                elapsed = time.perf_counter() - t0
                steps_per_sec = self.config.log_every / elapsed
                tokens_per_sec = steps_per_sec * self.config.effective_batch_size * self.config.max_seq_len
                print(
                    f"  step {self.global_step:6d}/{self.config.max_steps} | "
                    f"loss {accumulated_loss:.4f} | "
                    f"lr {lr:.2e} | "
                    f"{tokens_per_sec/1e3:.1f}K tok/s"
                )
                if self.writer:
                    self.writer.add_scalar("train/loss",           accumulated_loss, self.global_step)
                    self.writer.add_scalar("train/learning_rate",  lr,               self.global_step)
                    self.writer.add_scalar("train/tokens_per_sec", tokens_per_sec,   self.global_step)
                if self._wandb:
                    self._wandb.log({"train/loss": accumulated_loss, "lr": lr}, step=self.global_step)
                accumulated_loss = 0.0
                t0 = time.perf_counter()

            # ----------------------------------------------------------
            # Evaluation
            # ----------------------------------------------------------
            if self.eval_loader and self.global_step % self.config.eval_every == 0:
                eval_loss = self.evaluate()
                print(f"  ── eval loss: {eval_loss:.4f} (ppl: {math.exp(eval_loss):.2f}) ──")
                if self.writer:
                    self.writer.add_scalar("eval/loss",        eval_loss,              self.global_step)
                    self.writer.add_scalar("eval/perplexity",  math.exp(eval_loss),    self.global_step)
                if eval_loss < self.best_eval_loss:
                    self.best_eval_loss = eval_loss
                    self._save_checkpoint(is_best=True)
                self.model.train()

            # ----------------------------------------------------------
            # Checkpointing
            # ----------------------------------------------------------
            if self.global_step % self.config.save_every == 0:
                self._save_checkpoint()

        # Final save
        self._save_checkpoint(is_best=False, tag="final")
        if self.writer:
            self.writer.close()
        print(f"\nTraining complete. Best eval loss: {self.best_eval_loss:.4f}")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> float:
        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        for batch in self.eval_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels    = batch["labels"].to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model(input_ids=input_ids, labels=labels)
            total_loss += out.loss.item()
            total_steps += 1
            if total_steps >= 50:  # cap eval time
                break
        return total_loss / max(total_steps, 1)

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------

    def _save_checkpoint(self, is_best: bool = False, tag: Optional[str] = None):
        output_dir = Path(self.config.output_dir)
        step_tag = tag or f"step_{self.global_step}"
        ckpt_dir = output_dir / step_tag

        # Save model + config + training state
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(ckpt_dir)
        elif hasattr(self.model, "_orig_mod"):  # compiled model
            self.model._orig_mod.save_pretrained(ckpt_dir)

        # Training state
        import torch
        torch.save({
            "global_step": self.global_step,
            "optimizer":   self.optimizer.state_dict(),
            "scaler":      self.scaler.state_dict(),
            "best_eval_loss": self.best_eval_loss,
        }, ckpt_dir / "trainer_state.pt")

        if is_best:
            best_dir = output_dir / "best"
            if hasattr(self.model, "save_pretrained"):
                self.model.save_pretrained(best_dir)
            print(f"  ★ New best checkpoint saved → {best_dir}")

        # Prune old checkpoints
        self._prune_old_checkpoints(output_dir)
        print(f"  Checkpoint saved → {ckpt_dir}")

    def _load_checkpoint(self, ckpt_dir: str):
        from model import X1ForCausalLM
        ckpt_dir = Path(ckpt_dir)
        state_path = ckpt_dir / "trainer_state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=self.device)
            self.global_step = state["global_step"]
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            self.best_eval_loss = state.get("best_eval_loss", float("inf"))
            print(f"Resumed from step {self.global_step} at {ckpt_dir}")

    def _prune_old_checkpoints(self, output_dir: Path):
        """Keep only the last N step checkpoints."""
        n = self.config.keep_last_n_checkpoints
        step_dirs = sorted(
            [d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("step_")],
            key=lambda d: int(d.name.split("_")[1]),
        )
        for old in step_dirs[:-n]:
            import shutil
            shutil.rmtree(old)
