"""
Chapter 6: Inference and Model Management
==========================================

Text generation strategies (temperature, top-k, top-p),
model checkpointing, and loading pre-trained weights.

Videos covered:
  - Video 29: Temperature Scaling
  - Video 30: Top-k Sampling
  - Video 31: Saving/Loading Model Weights
  - Video 32: Loading Pre-trained GPT-2 Weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict
import os
import json


# ============================================================
# Video 29: Temperature Scaling
# ============================================================

def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Apply temperature scaling to logits before sampling.
    
    Temperature controls the randomness of generation:
    - T < 1.0: More focused, deterministic (good for code/facts)
    - T = 1.0: Balanced (default)
    - T > 1.0: More random, creative (good for brainstorming)
    - T -> 0: Greedy (always pick highest probability)
    
    Formula: logits' = logits / temperature
    
    Args:
        logits: Raw model outputs [vocab_size] or [batch, vocab_size]
        temperature: Temperature value (must be > 0)
    
    Returns:
        Scaled logits of same shape
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return logits / temperature


def greedy_decode(logits: torch.Tensor) -> torch.Tensor:
    """
    Greedy decoding: always pick the most likely token.
    Equivalent to temperature → 0.
    
    Pros: Deterministic, coherent
    Cons: Repetitive, boring, can get stuck in loops
    """
    return logits.argmax(dim=-1, keepdim=True)


# ============================================================
# Video 30: Top-k and Top-p (Nucleus) Sampling
# ============================================================

def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Keep only the top-k most likely tokens, set rest to -inf.
    
    Args:
        logits: [vocab_size] or [batch, vocab_size]
        k: Number of tokens to keep
    
    Returns:
        Filtered logits
    """
    if k <= 0:
        return logits
    
    # Find k-th largest value
    kth_vals = torch.topk(logits, min(k, logits.size(-1)))[0][..., -1, None]
    
    # Set everything below k-th to -inf
    logits = torch.where(logits < kth_vals, 
                         torch.full_like(logits, float('-inf')), 
                         logits)
    return logits


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """
    Nucleus (top-p) sampling: keep tokens with cumulative prob ≤ p.
    
    More adaptive than top-k — uses variable number of tokens
    depending on model confidence.
    
    Args:
        logits: [vocab_size] or [batch, vocab_size]
        p: Cumulative probability threshold (0 < p ≤ 1)
    
    Returns:
        Filtered logits
    """
    if p <= 0 or p >= 1:
        return logits
    
    # Sort logits descending
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    
    # Convert to probabilities
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    
    # Cumulative sum
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    
    # Find tokens to remove (cumsum > p)
    remove_mask = cumsum > p
    # Always keep at least 1 token
    remove_mask[..., 0] = False
    
    # Remove tokens
    sorted_logits[remove_mask] = float('-inf')
    
    # Restore original order
    logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)
    
    return logits


def sample_token(logits: torch.Tensor,
                 temperature: float = 1.0,
                 top_k: Optional[int] = None,
                 top_p: Optional[float] = None) -> torch.Tensor:
    """
    Sample a token from logits with temperature, top-k, and top-p.
    
    Pipeline:
    1. Apply temperature scaling
    2. Apply top-k filtering (optional)
    3. Apply top-p filtering (optional)
    4. Sample from filtered distribution
    
    Args:
        logits: [vocab_size] or [batch, vocab_size]
        temperature: Temperature for scaling
        top_k: If set, keep only top-k tokens
        top_p: If set, keep tokens until cumsum prob = top_p
    
    Returns:
        Sampled token indices [1] or [batch, 1]
    """
    # Step 1: Temperature
    logits = apply_temperature(logits, temperature)
    
    # Step 2: Top-k
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    
    # Step 3: Top-p
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    
    # Step 4: Sample
    probs = F.softmax(logits, dim=-1)
    
    # Handle case where all probs are 0 (shouldn't happen with good params)
    if probs.sum() == 0:
        return greedy_decode(logits)
    
    return torch.multinomial(probs, num_samples=1)


# ============================================================
# Complete Text Generator
# ============================================================

class TextGenerator:
    """
    Text generator with multiple sampling strategies.
    
    Supports:
    - Greedy decoding
    - Temperature sampling
    - Top-k sampling
    - Top-p (nucleus) sampling
    - Combined temperature + top-k + top-p
    """
    
    def __init__(self, model: nn.Module, tokenizer, device: str = 'cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    @torch.no_grad()
    def generate(self,
                 prompt: str,
                 max_new_tokens: int = 50,
                 temperature: float = 1.0,
                 top_k: Optional[int] = None,
                 top_p: Optional[float] = None,
                 stop_on_eos: bool = True) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Starting text
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering (None to disable)
            top_p: Top-p filtering (None to disable)
            stop_on_eos: Stop when end-of-sequence token is generated
        
        Returns:
            Generated text string
        """
        self.model.eval()
        
        # Encode prompt
        input_ids = self.tokenizer.encode(prompt)
        input_tensor = torch.tensor([input_ids], device=self.device)
        
        # Track generated tokens
        generated = list(input_ids)
        
        for _ in range(max_new_tokens):
            # Crop to max context length
            if len(generated) > 1024:
                context = generated[-1024:]
            else:
                context = generated
            
            context_tensor = torch.tensor([context], device=self.device)
            
            # Forward pass
            logits = self.model(context_tensor)
            next_logits = logits[0, -1, :]  # Last position
            
            # Sample
            next_token = sample_token(next_logits, temperature, top_k, top_p).item()
            
            # Stop on EOS token
            if stop_on_eos and next_token == self.tokenizer.eot_token:
                break
            
            generated.append(next_token)
        
        return self.tokenizer.decode(generated)
    
    @torch.no_grad()
    def generate_multiple(self,
                         prompt: str,
                         num_samples: int = 3,
                         **kwargs) -> List[str]:
        """Generate multiple samples for comparison."""
        return [self.generate(prompt, **kwargs) for _ in range(num_samples)]


# ============================================================
# Video 31: Saving and Loading Model Weights
# ============================================================

def save_model_weights(model: nn.Module, path: str, metadata: Optional[dict] = None):
    """
    Save model state dict with optional metadata.
    
    Args:
        model: The model to save
        path: File path (should end in .pt)
        metadata: Optional dict with info (epoch, loss, config, etc.)
    """
    save_dict = {
        'state_dict': model.state_dict(),
        'metadata': metadata or {},
    }
    torch.save(save_dict, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved model to {path} ({size_mb:.1f} MB)")


def load_model_weights(model: nn.Module, path: str, strict: bool = True) -> dict:
    """
    Load model state dict from file.
    
    Args:
        model: Model to load weights into
        path: File path
        strict: If False, allows partial loading (for fine-tuning)
    
    Returns:
        Metadata dict from checkpoint
    """
    checkpoint = torch.load(path, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        metadata = checkpoint.get('metadata', {})
    else:
        # Assume checkpoint IS the state dict
        state_dict = checkpoint
        metadata = {}
    
    model.load_state_dict(state_dict, strict=strict)
    print(f"Loaded weights from {path}")
    return metadata


def save_checkpoint(model: nn.Module,
                   optimizer: torch.optim.Optimizer,
                   scheduler,
                   step: int,
                   loss: float,
                   path: str,
                   config: Optional[dict] = None):
    """
    Save complete checkpoint for training resumption.
    
    Includes: model weights, optimizer state, scheduler state, training step
    """
    checkpoint = {
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'loss': loss,
        'config': config or {},
    }
    torch.save(checkpoint, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"Saved checkpoint: {path} ({size_mb:.1f} MB, step {step}, loss {loss:.4f})")


def load_checkpoint(model: nn.Module,
                   optimizer: Optional[torch.optim.Optimizer],
                   scheduler,
                   path: str) -> dict:
    """Load checkpoint and restore training state."""
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Loaded checkpoint: step {checkpoint['step']}, loss {checkpoint['loss']:.4f}")
    return checkpoint


# ============================================================
# Video 32: Loading Pre-trained GPT-2 Weights
# ============================================================

def load_pretrained_gpt2(model: nn.Module, model_size: str = 'gpt2') -> nn.Module:
    """
    Load OpenAI's pre-trained GPT-2 weights into our model.
    
    Maps HuggingFace GPT-2 parameter names to our naming convention.
    
    Args:
        model: Our GPT2 model instance
        model_size: 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'
    
    Returns:
        Model with loaded pre-trained weights
    """
    try:
        from transformers import GPT2LMHeadModel
    except ImportError:
        raise ImportError("Install transformers: pip install transformers")
    
    print(f"Downloading/loading {model_size} weights...")
    pretrained = GPT2LMHeadModel.from_pretrained(model_size)
    pretrained_state = pretrained.state_dict()
    
    # Build mapping: HuggingFace name → our name
    n_layer = len(model.blocks) if hasattr(model, 'blocks') else 12
    
    mapping = {
        'transformer.wte.weight': 'token_embedding.weight',
        'transformer.wpe.weight': 'position_embedding.weight',
        'transformer.ln_f.weight': 'ln_final.weight',
        'transformer.ln_f.bias': 'ln_final.bias',
        'lm_head.weight': 'lm_head.weight',
    }
    
    for i in range(n_layer):
        mapping.update({
            f'transformer.h.{i}.ln_1.weight': f'blocks.{i}.ln1.weight',
            f'transformer.h.{i}.ln_1.bias': f'blocks.{i}.ln1.bias',
            f'transformer.h.{i}.attn.c_attn.weight': f'blocks.{i}.attn.qkv.weight',
            f'transformer.h.{i}.attn.c_attn.bias': f'blocks.{i}.attn.qkv.bias',
            f'transformer.h.{i}.attn.c_proj.weight': f'blocks.{i}.attn.proj.weight',
            f'transformer.h.{i}.attn.c_proj.bias': f'blocks.{i}.attn.proj.bias',
            f'transformer.h.{i}.ln_2.weight': f'blocks.{i}.ln2.weight',
            f'transformer.h.{i}.ln_2.bias': f'blocks.{i}.ln2.bias',
            f'transformer.h.{i}.mlp.c_fc.weight': f'blocks.{i}.ffn.net.0.weight',
            f'transformer.h.{i}.mlp.c_fc.bias': f'blocks.{i}.ffn.net.0.bias',
            f'transformer.h.{i}.mlp.c_proj.weight': f'blocks.{i}.ffn.net.2.weight',
            f'transformer.h.{i}.mlp.c_proj.bias': f'blocks.{i}.ffn.net.2.bias',
        })
    
    # Load mapped weights
    our_state = model.state_dict()
    loaded = 0
    missing = []
    
    for hf_name, our_name in mapping.items():
        if hf_name in pretrained_state and our_name in our_state:
            param = pretrained_state[hf_name]
            
            # Handle shape mismatches (transpose if needed)
            if param.shape != our_state[our_name].shape:
                param = param.T
                if param.shape != our_state[our_name].shape:
                    print(f"Shape mismatch for {our_name}: {param.shape} vs {our_state[our_name].shape}")
                    continue
            
            our_state[our_name] = param
            loaded += 1
        elif our_name in our_state:
            missing.append(hf_name)
    
    model.load_state_dict(our_state, strict=False)
    print(f"Loaded {loaded}/{len(mapping)} parameter groups")
    
    if missing:
        print(f"Missing from pretrained: {missing[:5]}...")
    
    return model


# ============================================================
# Model Info Utility
# ============================================================

def model_info(model: nn.Module) -> dict:
    """Get information about a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'total_parameters': total,
        'trainable_parameters': trainable,
        'non_trainable': total - trainable,
        'size_mb': total * 4 / (1024 * 1024),  # float32
        'size_mb_fp16': total * 2 / (1024 * 1024),  # float16
        'num_layers': len([m for m in model.modules() if isinstance(m, nn.ModuleList)]),
    }
    return info


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 6: Inference and Model Management")
    print("=" * 60)
    
    # Demo temperature effects
    print("\n--- Temperature Demo ---")
    logits = torch.tensor([2.0, 1.0, 0.5, 0.1, -0.5])
    
    for temp in [0.3, 0.7, 1.0, 1.5]:
        scaled = apply_temperature(logits, temp)
        probs = F.softmax(scaled, dim=-1)
        print(f"T={temp}: {probs.tolist()}")
    
    # Demo top-k
    print("\n--- Top-k Demo ---")
    big_logits = torch.randn(20)
    for k in [1, 3, 5, 10]:
        filtered = top_k_filter(big_logits.clone(), k)
        n_kept = (filtered > float('-inf')).sum().item()
        print(f"k={k}: kept {n_kept} tokens")
    
    # Demo top-p
    print("\n--- Top-p Demo ---")
    for p in [0.3, 0.5, 0.9, 1.0]:
        filtered = top_p_filter(big_logits.clone(), p)
        n_kept = (filtered > float('-inf')).sum().item()
        print(f"p={p}: kept {n_kept} tokens")
    
    print("\n✓ Inference utilities ready!")
