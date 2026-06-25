"""
Chapter 1: Introduction and Foundations
========================================

This file contains introductory code, utility functions, and setup
that will be used throughout the series. The first 6 videos are
primarily conceptual, so this file establishes our foundation.

Videos covered:
  - Video 01: Series Introduction
  - Video 02: LLM Basics
  - Video 03: Pretraining vs Finetuning
  - Video 04: What are Transformers?
  - Video 05: How does GPT-3 work?
  - Video 06: Stages of Building an LLM
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List
import json

# ============================================================
# Video 02: LLM Basics — Understanding Parameters and Scale
# ============================================================

def count_parameters(model: nn.Module) -> int:
    """
    Count the total number of trainable parameters in a model.
    This helps us understand model scale and compare different sizes.
    
    Example:
        gpt2_small = GPT2Model(vocab_size=50257, n_layer=12, n_head=12, n_embd=768)
        params = count_parameters(gpt2_small)
        print(f"Model has {params/1e6:.1f}M parameters")
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_summary(model: nn.Module, name: str = "Model") -> None:
    """
    Print a nice summary of model architecture and parameter count.
    Use this to quickly inspect any model you build.
    """
    total = count_parameters(model)
    print(f"\n{'='*50}")
    print(f"{name} Summary")
    print(f"{'='*50}")
    print(f"Total parameters: {total:,} ({total/1e6:.2f}M)")
    print(f"Total parameters: {total/1e9:.2f}B" if total >= 1e9 else "")
    
    # Breakdown by component
    print(f"\nParameter breakdown:")
    for name_module, module in model.named_children():
        module_params = count_parameters(module)
        pct = 100 * module_params / total if total > 0 else 0
        print(f"  {name_module:20s}: {module_params:12,} ({pct:5.2f}%)")
    print(f"{'='*50}\n")


# ============================================================
# Video 03: Pretraining vs Finetuning — Training Configurations
# ============================================================

class TrainingConfig:
    """
    Configuration class for training stages.
    Pretraining and finetuning use very different hyperparameters.
    
    Pretraining needs: large batch size, high learning rate, many epochs
    Finetuning needs: small batch size, low learning rate, few epochs
    """
    
    def __init__(self, 
                 stage: str = "pretraining",
                 batch_size: int = 8,
                 learning_rate: float = 5e-4,
                 max_epochs: int = 10,
                 max_seq_len: int = 256,
                 warmup_steps: int = 100,
                 weight_decay: float = 0.1,
                 grad_clip: float = 1.0,
                 eval_interval: int = 500,
                 device: str = "cuda"):
        self.stage = stage
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.max_seq_len = max_seq_len
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip  # Gradient clipping for stability
        self.eval_interval = eval_interval
        self.device = device
    
    @classmethod
    def pretraining_config(cls, batch_size: int = 12) -> "TrainingConfig":
        """Standard pretraining configuration."""
        return cls(
            stage="pretraining",
            batch_size=batch_size,
            learning_rate=6e-4,  # Standard GPT-2 lr
            max_epochs=10,
            max_seq_len=1024,
            warmup_steps=2000,
            weight_decay=0.1,
        )
    
    @classmethod
    def finetuning_config(cls, batch_size: int = 2) -> "TrainingConfig":
        """Conservative finetuning configuration — lower lr, smaller batches."""
        return cls(
            stage="finetuning",
            batch_size=batch_size,
            learning_rate=1e-5,  # Much lower for fine-tuning
            max_epochs=3,         # Don't overfit
            max_seq_len=512,
            warmup_steps=100,
            weight_decay=0.01,   # Less regularization needed
        )
    
    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}
    
    def save(self, path: str) -> None:
        """Save config to JSON for reproducibility."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "TrainingConfig":
        """Load config from JSON."""
        with open(path) as f:
            return cls(**json.load(f))


# ============================================================
# Video 04: Transformer Math — Understanding Attention Complexity
# ============================================================

def attention_complexity(seq_len: int, d_model: int) -> dict:
    """
    Compute the computational complexity of self-attention.
    This helps us understand why transformers scale the way they do.
    
    For a sequence of length n and model dimension d:
    - Q, K, V projections: O(n × d²) — three matrix multiplications
    - Attention scores (Q×K^T): O(n² × d) — the expensive part
    - Softmax + reweighting: O(n² × d)
    - Output projection: O(n × d²)
    
    The n² term is why long sequences are expensive!
    """
    qkv_proj = 3 * seq_len * d_model * d_model
    attention_scores = seq_len * seq_len * d_model
    output_proj = seq_len * d_model * d_model
    total = qkv_proj + 2 * attention_scores + output_proj
    
    return {
        "qkv_projection": qkv_proj,
        "attention_scores": attention_scores,
        "output_projection": output_proj,
        "total_flops": total,
        "memory_for_attn_matrix": seq_len * seq_len * 4,  # 4 bytes per float32
    }


def print_attention_analysis(seq_lengths: List[int], d_model: int = 768) -> None:
    """
    Print a table showing how attention cost grows with sequence length.
    The quadratic growth (n²) is the key bottleneck.
    """
    print(f"\nAttention complexity analysis (d_model={d_model}):")
    print(f"{'Seq Len':>8} {'Total FLOPs':>14} {'Memory (MB)':>12}")
    print("-" * 40)
    
    for n in seq_lengths:
        comp = attention_complexity(n, d_model)
        flops = comp["total_flops"]
        memory_mb = comp["memory_for_attn_matrix"] / (1024 * 1024)
        print(f"{n:>8} {flops:>14,} {memory_mb:>12.2f}")


# ============================================================
# Video 05: GPT-3 Scale — Understanding Model Configurations
# ============================================================

class GPTConfig:
    """
    Configuration for GPT models of various sizes.
    
    GPT-2 family sizes:
      - Small (124M):  12 layers, 12 heads, 768 embedding dim
      - Medium (350M): 24 layers, 16 heads, 1024 embedding dim
      - Large (774M):  36 layers, 20 heads, 1280 embedding dim
      - XL (1.5B):     48 layers, 25 heads, 1600 embedding dim
    
    GPT-3 family scales much further:
      - Small (125M), Medium (350M), Large (760M)
      - XL (1.3B), 2.7B, 6.7B, 13B, 175B (Davinci)
    """
    
    def __init__(self,
                 vocab_size: int = 50257,      # GPT-2 BPE vocabulary size
                 n_positions: int = 1024,       # Maximum sequence length
                 n_layer: int = 12,              # Number of transformer blocks
                 n_head: int = 12,               # Attention heads per layer
                 n_embd: int = 768,              # Embedding dimension (d_model)
                 dropout: float = 0.1,           # Regularization
                 layer_norm_eps: float = 1e-5,
                 activation_function: str = "gelu"):
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_embd = n_embd
        self.dropout = dropout
        self.layer_norm_eps = layer_norm_eps
        self.activation_function = activation_function
    
    @classmethod
    def gpt2_small(cls) -> "GPTConfig":
        """GPT-2 Small (124M parameters) — our target model."""
        return cls(n_layer=12, n_head=12, n_embd=768)
    
    @classmethod
    def gpt2_medium(cls) -> "GPTConfig":
        """GPT-2 Medium (350M parameters)."""
        return cls(n_layer=24, n_head=16, n_embd=1024)
    
    @classmethod
    def gpt2_large(cls) -> "GPTConfig":
        """GPT-2 Large (774M parameters)."""
        return cls(n_layer=36, n_head=20, n_embd=1280)
    
    @classmethod
    def gpt2_xl(cls) -> "GPTConfig":
        """GPT-2 XL (1.5B parameters)."""
        return cls(n_layer=48, n_head=25, n_embd=1600)
    
    @classmethod
    def gpt3_175b(cls) -> "GPTConfig":
        """GPT-3 175B (Davinci) — for comparison only!"""
        return cls(n_layer=96, n_head=96, n_embd=12288)
    
    @property
    def head_dim(self) -> int:
        """Each attention head operates on a subspace of this dimension."""
        return self.n_embd // self.n_head
    
    def estimate_parameters(self) -> int:
        """
        Estimate total parameter count.
        
        Rough breakdown for GPT-2 Small:
          - Embeddings:     50257 × 768 × 2 ≈ 77M (token + positional)
          - Attention:      12 × 4 × 768²    ≈ 28M (Q,K,V,O projections)
          - FFN:            12 × 8 × 768²    ≈ 56M (4× expansion in FFN)
          - LayerNorm:      ~2M
          - Total:          ~124M ✓
        """
        emb = self.vocab_size * self.n_embd + self.n_positions * self.n_embd
        # Each layer: 4 linear layers for attention (Q,K,V,O) + 2 for FFN
        attn_per_layer = 4 * self.n_embd * self.n_embd
        ffn_per_layer = 2 * self.n_embd * (4 * self.n_embd)  # FFN expands by 4×
        # LayerNorm: 2 parameters per layer × 2 norms × n_layer
        layernorm = 2 * 2 * self.n_layer * self.n_embd
        # Final layer norm + language modeling head
        final = self.n_embd + self.vocab_size * self.n_embd
        
        total = emb + self.n_layer * (attn_per_layer + ffn_per_layer) + layernorm + final
        return total


def compare_gpt_sizes() -> None:
    """Print a comparison table of different GPT model sizes."""
    configs = [
        ("GPT-2 Small (124M)", GPTConfig.gpt2_small()),
        ("GPT-2 Medium (350M)", GPTConfig.gpt2_medium()),
        ("GPT-2 Large (774M)", GPTConfig.gpt2_large()),
        ("GPT-2 XL (1.5B)", GPTConfig.gpt2_xl()),
        ("GPT-3 (175B)", GPTConfig.gpt3_175b()),
    ]
    
    print(f"\n{'Model':<20} {'Layers':>6} {'Heads':>6} {'d_model':>8} {'Params':>12}")
    print("-" * 60)
    for name, cfg in configs:
        est_params = cfg.estimate_parameters()
        print(f"{name:<20} {cfg.n_layer:>6} {cfg.n_head:>6} {cfg.n_embd:>8} {est_params/1e6:>10.1f}M")


# ============================================================
# Video 06: Stages Pipeline — Checkpointing & Utilities
# ============================================================

def save_checkpoint(model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int,
                    loss: float,
                    path: str,
                    config: Optional[dict] = None) -> None:
    """
    Save a training checkpoint. Always save optimizer state too
    so you can resume training exactly where you left off.
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': config or {},
    }
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path} (epoch {epoch}, loss {loss:.4f})")


def load_checkpoint(path: str, 
                    model: nn.Module, 
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    device: str = "cpu") -> dict:
    """
    Load a checkpoint and restore model (and optionally optimizer) state.
    Returns the checkpoint dict so you can access epoch, loss, etc.
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded: {path} (epoch {checkpoint.get('epoch', '?')})")
    return checkpoint


def get_device() -> str:
    """
    Get the best available device.
    CUDA is ~10-100× faster than CPU for training.
    """
    if torch.cuda.is_available():
        device = "cuda"
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        device = "mps"  # Apple Silicon
        print("Using Apple Silicon MPS")
    else:
        device = "cpu"
        print("Using CPU (training will be slow)")
    return device


# ============================================================
# Quick sanity check
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 1: Introduction and Foundations")
    print("=" * 60)
    
    # Show GPT model size comparison
    compare_gpt_sizes()
    
    # Show attention complexity analysis
    print_attention_analysis([128, 256, 512, 1024, 2048, 4096], d_model=768)
    
    # Show training configs
    print("\n" + "=" * 60)
    print("Training Configurations:")
    print("=" * 60)
    
    pretrain = TrainingConfig.pretraining_config()
    print(f"\nPretraining: lr={pretrain.learning_rate}, "
          f"batch={pretrain.batch_size}, epochs={pretrain.max_epochs}")
    
    finetune = TrainingConfig.finetuning_config()
    print(f"Finetuning:  lr={finetune.learning_rate}, "
          f"batch={finetune.batch_size}, epochs={finetune.max_epochs}")
    
    # Check device
    print(f"\nDevice: {get_device()}")
    
    print("\n✓ Chapter 1 foundation code ready!")
