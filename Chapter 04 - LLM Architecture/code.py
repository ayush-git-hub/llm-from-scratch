"""
Chapter 4: LLM Architecture
============================

Complete implementation of the GPT-2 model from scratch.
Includes every component: LayerNorm, GELU, FFN, TransformerBlock,
and the full GPT-2 model with 124M parameters.

Videos covered:
  - Video 19: Birds Eye View of LLM Architecture
  - Video 20: Layer Normalization
  - Video 21: GELU Activation Function
  - Video 22: Shortcut (Residual) Connections
  - Video 23: Coding the Transformer Block
  - Video 24: Coding the 124M Parameter GPT-2 Model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, List


# ============================================================
# Video 20: Layer Normalization
# ============================================================

class LayerNorm(nn.Module):
    """
    Layer Normalization — normalizes across the feature dimension.
    
    Unlike BatchNorm which normalizes across the batch, LayerNorm
    normalizes each sample independently. This makes it ideal for
    LLMs where batch sizes can be small and sequences variable.
    
    Formula:
        y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
    
    Args:
        d_model: Feature dimension to normalize across
        eps: Small constant for numerical stability
    """
    
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable scale and shift parameters
        # gamma initialized to 1 (no change), beta to 0 (no shift)
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model] or [batch, d_model]
        
        Returns:
            Normalized tensor of same shape
        """
        # Compute mean and var across last dimension (features)
        # keepdim=True for broadcasting
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        
        # Normalize: (x - mean) / sqrt(var + eps)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # Scale and shift with learned parameters
        return self.gamma * x_norm + self.beta


# ============================================================
# Video 21: GELU Activation Function
# ============================================================

class GELU(nn.Module):
    """
    Gaussian Error Linear Unit (GELU) activation.
    
    GELU(x) = x * Φ(x) where Φ is the CDF of standard normal.
    
    Approximation used here (fast and accurate):
        GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    
    Why GELU over ReLU?
    - Smooth (differentiable everywhere)
    - Allows small negative values (no dead neurons)
    - Better performance in transformers
    
    In PyTorch 1.7+, you can just use nn.GELU() directly.
    """
    
    def __init__(self):
        super().__init__()
        self.sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The tanh approximation (fast)
        return 0.5 * x * (1.0 + torch.tanh(
            self.sqrt_2_over_pi * (x + 0.044715 * torch.pow(x, 3))
        ))


# ============================================================
# Video 22: Shortcut (Residual) Connections
# ============================================================

class ResidualConnection(nn.Module):
    """
    A residual connection: output = x + sublayer(LayerNorm(x))
    
    This is the Pre-LN formulation used in GPT-2.
    The gradient can flow directly through the '+' operation,
    preventing vanishing gradients in deep networks.
    
    Usage:
        x = x + attention(layer_norm(x))
        x = x + ffn(layer_norm(x))
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, sublayer: nn.Module) -> torch.Tensor:
        """
        Apply sublayer to normalized input, then add residual.
        
        Args:
            x: Input tensor
            sublayer: The module to apply (attention or FFN)
        
        Returns:
            x + dropout(sublayer(norm(x)))
        """
        return x + self.dropout(sublayer(self.norm(x)))


# ============================================================
# Video 21 (continued): Feed-Forward Network
# ============================================================

class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    Applied independently to each position in the sequence.
    Expands to 4× d_model, applies GELU, then projects back.
    
    Architecture:
        Linear(d_model → 4*d_model) → GELU → Linear(4*d_model → d_model)
    
    Parameters: 4*d_model² + 4*d_model² = ~5*d_model²
               = 5 × 768² = 2,949,120 for GPT-2
    
    Args:
        d_model: Model dimension
        dropout: Dropout rate
    """
    
    def __init__(self, d_model: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),   # Expansion: 768 → 3072
            nn.GELU(),                          # Activation
            nn.Linear(4 * d_model, d_model),   # Compression: 3072 → 768
            nn.Dropout(dropout),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        
        Returns:
            [batch, seq_len, d_model]
        """
        return self.net(x)


# ============================================================
# Video 16: Causal Self-Attention (from Chapter 3, refined)
# ============================================================

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with Pre-LN support.
    
    This version is designed to work with ResidualConnection
    for the Pre-LN transformer architecture.
    """
    
    def __init__(self, d_model: int = 768, n_heads: int = 12,
                 dropout: float = 0.1, max_seq_len: int = 1024,
                 use_flash: bool = False):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_flash = use_flash and hasattr(F, 'scaled_dot_product_attention')
        
        # Combined QKV projection
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask (True = mask out)
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("mask", mask)
        
        # Store attention weights for visualization
        self.last_attention = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        
        # QKV projection
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        
        # Reshape for multi-head
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention
        if self.use_flash:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.attn_dropout.p if self.training else 0.0
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
            scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
            attn = F.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            self.last_attention = attn
            out = attn @ v
        
        # Concatenate heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        out = self.resid_dropout(self.proj(out))
        return out


# ============================================================
# Video 23: The Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    """
    A single transformer block (Pre-LN variant).
    
    Contains:
        1. LayerNorm → CausalSelfAttention → Residual
        2. LayerNorm → FeedForward → Residual
    
    This is the fundamental repeating unit of GPT.
    Stacking N of these creates a deep transformer model.
    
    Parameters (GPT-2 Small):
        Attention:  2,359,296
        FFN:        4,718,592
        LayerNorm:      3,072
        Total:      ~7,080,960 per block
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
        max_seq_len: Maximum sequence length
    """
    
    def __init__(self, d_model: int = 768, n_heads: int = 12,
                 dropout: float = 0.1, max_seq_len: int = 1024,
                 use_flash: bool = False):
        super().__init__()
        
        # Pre-LN: normalization BEFORE sublayer
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len, use_flash)
        
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, seq_len, d_model]
        
        Returns:
            [batch, seq_len, d_model]
        """
        # Attention sub-layer with residual
        # x = x + attn(layer_norm(x))
        x = x + self.attn(self.ln1(x))
        
        # FFN sub-layer with residual
        # x = x + ffn(layer_norm(x))
        x = x + self.ffn(self.ln2(x))
        
        return x


# ============================================================
# Video 24: Complete GPT-2 Model
# ============================================================

class GPT2(nn.Module):
    """
    Complete GPT-2 implementation from scratch.
    
    Architecture (GPT-2 Small):
        - Token Embedding:    50,257 × 768  = 38.6M params
        - Position Embedding: 1,024 × 768   = 0.8M params
        - 12 × Transformer Blocks             = 85.0M params
        - Final LayerNorm:                     = 1.5K params
        - Output head (shared weights):        = 0 params
        - Total:                               = ~124M params
    
    The output projection (lm_head) shares weights with the
    token_embedding, saving ~38M parameters (31%).
    
    Args:
        vocab_size: Size of vocabulary (50,257 for GPT-2)
        n_positions: Maximum sequence length (1,024 for GPT-2)
        n_layer: Number of transformer blocks (12 for GPT-2 Small)
        n_head: Number of attention heads (12 for GPT-2 Small)
        n_embd: Embedding dimension / d_model (768 for GPT-2)
        dropout: Dropout probability
        use_flash: Whether to use Flash Attention
    """
    
    def __init__(self,
                 vocab_size: int = 50257,
                 n_positions: int = 1024,
                 n_layer: int = 12,
                 n_head: int = 12,
                 n_embd: int = 768,
                 dropout: float = 0.1,
                 use_flash: bool = False):
        super().__init__()
        
        self.n_embd = n_embd
        self.vocab_size = vocab_size
        self.n_positions = n_positions
        
        # Input embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(n_positions, n_embd)
        self.dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, dropout, n_positions, use_flash)
            for _ in range(n_layer)
        ])
        
        # Final layer normalization
        self.ln_final = nn.LayerNorm(n_embd)
        
        # Language modeling head: projects from d_model to vocab_size
        # bias=False because we use softmax (additive bias doesn't matter)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Weight tying: share weights between input embedding and output head
        # This saves ~38M parameters and improves performance
        self.token_embedding.weight = self.lm_head.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Print model summary
        self._print_summary()
    
    def _init_weights(self, module):
        """
        GPT-2 uses simple normal initialization with std=0.02.
        The Pre-LN architecture doesn't need fancy init schemes.
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def _print_summary(self):
        """Print a summary of model architecture and parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"\n{'='*60}")
        print(f"GPT-2 Model Summary")
        print(f"{'='*60}")
        print(f"Configuration:")
        print(f"  Layers:        {len(self.blocks)}")
        print(f"  Heads:         {self.blocks[0].attn.n_heads}")
        print(f"  d_model:       {self.n_embd}")
        print(f"  Vocab size:    {self.vocab_size:,}")
        print(f"  Max seq len:   {self.n_positions:,}")
        print(f"\nParameters:")
        print(f"  Total:         {total:,} ({total/1e6:.1f}M)")
        print(f"  Trainable:     {trainable:,}")
        print(f"  Non-trainable: {total - trainable:,}")
        print(f"{'='*60}\n")
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            input_ids: [batch_size, seq_len] — integer token IDs
        
        Returns:
            logits: [batch_size, seq_len, vocab_size]
        """
        B, T = input_ids.size()
        
        # Token embeddings: [B, T] → [B, T, n_embd]
        tok_emb = self.token_embedding(input_ids)
        
        # Position embeddings: [T] → [T, n_embd]
        positions = torch.arange(T, device=input_ids.device)
        pos_emb = self.position_embedding(positions)
        
        # Combine embeddings
        x = self.dropout(tok_emb + pos_emb)
        
        # Pass through transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_final(x)
        
        # Project to vocabulary: [B, T, n_embd] → [B, T, vocab_size]
        logits = self.lm_head(x)
        
        return logits
    
    def count_parameters(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def get_parameter_breakdown(self) -> dict:
        """Detailed parameter count by component."""
        return {
            'token_embedding': self.token_embedding.weight.numel(),
            'position_embedding': self.position_embedding.weight.numel(),
            'transformer_blocks': sum(
                sum(p.numel() for p in block.parameters())
                for block in self.blocks
            ),
            'final_layernorm': sum(p.numel() for p in self.ln_final.parameters()),
            'lm_head': sum(p.numel() for p in self.lm_head.parameters()),
        }
    
    @torch.no_grad()
    def generate(self,
                 input_ids: torch.Tensor,
                 max_new_tokens: int = 50,
                 temperature: float = 1.0,
                 top_k: Optional[int] = None) -> torch.Tensor:
        """
        Generate tokens autoregressively.
        
        Args:
            input_ids: [batch, seq_len] — starting tokens
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature (0 = greedy, >1 = random)
            top_k: If set, only sample from top-k most likely tokens
        
        Returns:
            [batch, seq_len + max_new_tokens] — completed sequence
        """
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop to max context length
            idx_cond = input_ids if input_ids.size(1) <= self.n_positions else input_ids[:, -self.n_positions:]
            
            # Forward pass
            logits = self(idx_cond)
            
            # Focus on last token
            logits = logits[:, -1, :] / temperature  # [batch, vocab_size]
            
            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [batch, 1]
            
            # Append
            input_ids = torch.cat([input_ids, next_token], dim=1)
        
        return input_ids


# ============================================================
# Factory Functions for Different GPT-2 Sizes
# ============================================================

def gpt2_small(vocab_size: int = 50257, use_flash: bool = False, **kwargs) -> GPT2:
    """GPT-2 Small: 124M parameters. Default size for most applications."""
    return GPT2(vocab_size=vocab_size, n_layer=12, n_head=12, n_embd=768,
                use_flash=use_flash, **kwargs)

def gpt2_medium(vocab_size: int = 50257, use_flash: bool = False, **kwargs) -> GPT2:
    """GPT-2 Medium: 350M parameters."""
    return GPT2(vocab_size=vocab_size, n_layer=24, n_head=16, n_embd=1024,
                use_flash=use_flash, **kwargs)

def gpt2_large(vocab_size: int = 50257, use_flash: bool = False, **kwargs) -> GPT2:
    """GPT-2 Large: 774M parameters."""
    return GPT2(vocab_size=vocab_size, n_layer=36, n_head=20, n_embd=1280,
                use_flash=use_flash, **kwargs)

def gpt2_xl(vocab_size: int = 50257, use_flash: bool = False, **kwargs) -> GPT2:
    """GPT-2 XL: 1.5B parameters."""
    return GPT2(vocab_size=vocab_size, n_layer=48, n_head=25, n_embd=1600,
                use_flash=use_flash, **kwargs)


# ============================================================
# Utility: Test and Verify the Model
# ============================================================

def test_gpt2():
    """
    Comprehensive test suite for the GPT-2 implementation.
    Verifies shapes, parameter counts, and causal masking.
    """
    print("=" * 70)
    print("GPT-2 Model Test Suite")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Create small model for testing
    print("\n--- Test 1: Model Creation ---")
    model = gpt2_small(use_flash=False).to(device)
    total_params = model.count_parameters()
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    
    # 2. Parameter breakdown
    print("\n--- Test 2: Parameter Breakdown ---")
    breakdown = model.get_parameter_breakdown()
    for name, count in breakdown.items():
        pct = 100 * count / total_params
        print(f"  {name:20s}: {count:12,} ({pct:5.2f}%)")
    
    # 3. Forward pass shape test
    print("\n--- Test 3: Forward Pass ---")
    batch_size, seq_len = 2, 64
    dummy_input = torch.randint(0, 50257, (batch_size, seq_len), device=device)
    logits = model(dummy_input)
    
    expected_shape = (batch_size, seq_len, 50257)
    assert logits.shape == expected_shape, f"Expected {expected_shape}, got {logits.shape}"
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {logits.shape} ✓")
    
    # 4. Causality test
    print("\n--- Test 4: Causal Masking ---")
    test_input = torch.randint(0, 100, (1, 10), device=device)
    logits_10 = model(test_input)
    
    # Truncate and check if first few logits match
    logits_5 = model(test_input[:, :5])
    
    # For a causal model, logits for positions 0-4 should be identical
    # regardless of future tokens
    max_diff = (logits_10[:, :5] - logits_5).abs().max().item()
    print(f"Max difference between full and truncated: {max_diff:.6f}")
    assert max_diff < 1e-5, "Causality violated!"
    print("Causal masking working correctly ✓")
    
    # 5. Generation test
    print("\n--- Test 5: Generation ---")
    prompt = torch.randint(0, 50257, (1, 5), device=device)
    generated = model.generate(prompt, max_new_tokens=10, temperature=1.0)
    print(f"Prompt length:  {prompt.size(1)}")
    print(f"Generated length: {generated.size(1)}")
    assert generated.size(1) == prompt.size(1) + 10
    print("Generation working correctly ✓")
    
    # 6. Different model sizes
    print("\n--- Test 6: Model Size Comparison ---")
    for name, builder in [("Small", gpt2_small), ("Medium", gpt2_medium)]:
        m = builder()
        params = sum(p.numel() for p in m.parameters())
        print(f"  GPT-2 {name:6s}: {params:>12,} ({params/1e6:>6.1f}M)")
    
    print("\n" + "=" * 70)
    print("✓ All tests passed!")
    print("=" * 70)
    
    return model


# ============================================================
# Run tests
# ============================================================

if __name__ == "__main__":
    test_gpt2()
