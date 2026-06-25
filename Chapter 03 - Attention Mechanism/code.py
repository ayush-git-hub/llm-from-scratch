"""
Chapter 3: The Attention Mechanism
===================================

Complete implementation of all attention variants from scratch.
Progresses from simple attention to full multi-head causal attention.

Videos covered:
  - Video 13: Introduction to Attention
  - Video 14: Simplified Attention (no trainable weights)
  - Video 15: Self-Attention with Q, K, V matrices
  - Video 16: Causal Self-Attention
  - Video 17: Multi-Head Attention Part 1
  - Video 18: Multi-Head Attention Part 2 (mathematics)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# ============================================================
# Video 14: Simplified Attention (no trainable weights)
# ============================================================

def simplified_attention(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    The simplest possible attention — no trainable parameters.
    
    Uses the input vectors directly as Q, K, and V.
    The output is a weighted average of all input vectors,
    where weights come from dot product similarities.
    
    This reveals attention in its purest form before adding
    the complexity of learned projections.
    
    Args:
        x: [batch, seq_len, d_model] — input vectors
    
    Returns:
        output: [batch, seq_len, d_model] — attended vectors
        weights: [batch, seq_len, seq_len] — attention weights
    """
    d_model = x.size(-1)
    
    # Step 1: Compute attention scores (dot product of all pairs)
    # scores[i, j] = dot(x[i], x[j])
    scores = x @ x.transpose(-2, -1)  # [B, T, T]
    
    # Step 2: Scale to prevent softmax saturation
    # Large values → sharp softmax → vanishing gradients
    scores = scores / math.sqrt(d_model)
    
    # Step 3: Softmax — convert scores to probabilities
    # Each row sums to 1.0
    weights = F.softmax(scores, dim=-1)  # [B, T, T]
    
    # Step 4: Weighted average — apply attention to values
    # output[i] = sum_j(weights[i, j] * x[j])
    output = weights @ x  # [B, T, d_model]
    
    return output, weights


def demonstrate_simplified_attention():
    """
    Visual example showing how simplified attention works.
    
    We create 4 token vectors where tokens 1 and 2 are similar,
    token 3 is a combination, and token 4 is different.
    The attention weights should reflect these relationships.
    """
    print("=" * 60)
    print("DEMONSTRATION: Simplified Attention")
    print("=" * 60)
    
    # 4 tokens with clear similarity patterns
    x = torch.tensor([
        [1.0, 0.0, 0.0, 0.0],   # token 0: unique
        [0.0, 1.0, 0.0, 0.0],   # token 1: unique
        [0.5, 0.5, 0.0, 0.0],   # token 2: mix of 0 and 1
        [0.0, 0.0, 0.0, 1.0],   # token 3: completely different
    ]).unsqueeze(0)  # Add batch dimension
    
    print(f"\nInput vectors (4 tokens, 4 dims each):")
    for i, vec in enumerate(x[0]):
        print(f"  Token {i}: {vec.tolist()}")
    
    output, weights = simplified_attention(x)
    
    print(f"\nAttention weight matrix:")
    print(f"        {' '.join(f'T{i:>5}' for i in range(4))}")
    for i, row in enumerate(weights[0]):
        vals = ' '.join(f'{v:>5.2f}' for v in row)
        print(f"  T{i} -> [{vals}]")
    
    print(f"\nObservations:")
    print(f"  Token 0 attends most to itself (t0={weights[0,0,0]:.2f})")
    print(f"  Token 2 (mix) attends to both 0 and 1:")
    print(f"    -> T0: {weights[0,2,0]:.2f}, T1: {weights[0,2,1]:.2f}")
    print(f"  Token 3 is isolated -> only attends to itself: {weights[0,3,3]:.2f}")
    
    return output, weights


# ============================================================
# Video 15: Self-Attention with Q, K, V Matrices
# ============================================================

class SelfAttention(nn.Module):
    """
    Single-head self-attention with learned Q, K, V projections.
    
    This is the building block that adds trainable parameters
    to the simplified attention. The model learns:
      - W_q: what aspects to use for querying
      - W_k: what aspects to expose for matching
      - W_v: what information to pass along
    
    Args:
        d_model: Dimension of input/output vectors
        d_k: Dimension of Q, K, V projections (default: d_model)
    """
    
    def __init__(self, d_model: int = 768, d_k: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k or d_model  # Default to d_model if not specified
        
        # Separate projections for Q, K, V
        # Each projects from d_model to d_k dimensions
        self.W_q = nn.Linear(d_model, self.d_k, bias=False)
        self.W_k = nn.Linear(d_model, self.d_k, bias=False)
        self.W_v = nn.Linear(d_model, self.d_k, bias=False)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [batch, seq_len, d_model]
        
        Returns:
            output: [batch, seq_len, d_k]
            weights: [batch, seq_len, seq_len]
        """
        # Project inputs to Q, K, V
        Q = self.W_q(x)  # [B, T, d_k]
        K = self.W_k(x)  # [B, T, d_k]
        V = self.W_v(x)  # [B, T, d_k]
        
        # Attention scores: Q @ K^T
        scores = Q @ K.transpose(-2, -1)  # [B, T, T]
        
        # Scale by sqrt(d_k)
        scores = scores / math.sqrt(self.d_k)
        
        # Softmax
        weights = F.softmax(scores, dim=-1)  # [B, T, T]
        
        # Apply to values
        output = weights @ V  # [B, T, d_k]
        
        return output, weights


# ============================================================
# Video 16: Causal (Masked) Self-Attention
# ============================================================

class CausalSelfAttention(nn.Module):
    """
    Causal self-attention with masking to prevent looking at future tokens.
    
    This is THE key component that makes GPT autoregressive.
    During training AND generation, each position can only attend
    to itself and previous positions.
    
    The causal mask is a triangular matrix that sets attention
    scores for future positions to -infinity before softmax.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
        max_seq_len: Maximum sequence length (for mask buffer)
    """
    
    def __init__(self, d_model: int = 768, n_heads: int = 12, 
                 dropout: float = 0.1, max_seq_len: int = 1024):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 64 for GPT-2
        self.scale = self.d_k ** -0.5  # 1/sqrt(d_k)
        
        # Combined QKV projection for efficiency
        # Outputs 3*d_model, which we split into Q, K, V
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        
        # Output projection: concat heads → final output
        self.proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Pre-create causal mask as buffer (not a parameter)
        # True = mask out (will be set to -inf)
        # Upper triangle (excluding diagonal) = future positions
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("mask", mask)
    
    def forward(self, x: torch.Tensor, return_weights: bool = False):
        """
        Args:
            x: [batch, seq_len, d_model]
            return_weights: If True, also return attention weights
        
        Returns:
            output: [batch, seq_len, d_model]
            attn_weights (optional): [batch, n_heads, seq_len, seq_len]
        """
        B, T, C = x.size()
        
        # Step 1: QKV projection → split into Q, K, V
        # qkv shape: [B, T, 3*C]
        qkv = self.qkv(x)
        
        # Split: each has shape [B, T, C]
        q, k, v = qkv.split(self.d_model, dim=2)
        
        # Step 2: Reshape for multi-head
        # [B, T, C] → [B, T, n_heads, d_k] → [B, n_heads, T, d_k]
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Step 3: Attention scores
        # [B, heads, T, d_k] @ [B, heads, d_k, T] = [B, heads, T, T]
        scores = (q @ k.transpose(-2, -1)) * self.scale
        
        # Step 4: Apply causal mask
        # Only keep lower triangle (positions ≤ current)
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
        
        # Step 5: Softmax
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        
        # Step 6: Apply attention to values
        # [B, heads, T, T] @ [B, heads, T, d_k] = [B, heads, T, d_k]
        out = attn @ v
        
        # Step 7: Concatenate heads
        # [B, heads, T, d_k] → [B, T, heads, d_k] → [B, T, C]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Step 8: Output projection
        out = self.resid_dropout(self.proj(out))
        
        if return_weights:
            return out, attn
        return out


# ============================================================
# Video 17-18: Multi-Head Attention (Full Implementation)
# ============================================================

class MultiHeadAttention(nn.Module):
    """
    Complete multi-head causal self-attention implementation.
    
    This is the attention layer used in GPT-2. Key features:
    - Multiple attention heads operating in parallel
    - Causal masking for autoregressive generation
    - Combined QKV for computational efficiency
    - Dropout on attention weights and output
    
    Mathematical breakdown (for GPT-2 Small):
      - d_model = 768, n_heads = 12, d_k = 64
      - QKV params: 768 × 2304 = 1,769,472
      - Output proj: 768 × 768 = 589,824
      - Total per layer: 2,359,296 parameters
    
    Args:
        d_model: Model dimension (768 for GPT-2 small)
        n_heads: Number of parallel attention heads (12 for GPT-2)
        dropout: Dropout probability
        max_seq_len: Maximum sequence length
        use_flash: Whether to use Flash Attention (if available)
    """
    
    def __init__(self, d_model: int = 768, n_heads: int = 12,
                 dropout: float = 0.1, max_seq_len: int = 1024,
                 use_flash: bool = False):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_flash = use_flash and hasattr(F, 'scaled_dot_product_attention')
        
        # Combined QKV: more efficient than separate layers
        # 3 * d_model because we output Q, K, V concatenated
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        
        # Output projection after concatenating heads
        self.proj = nn.Linear(d_model, d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        
        # Causal mask buffer
        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer("mask", mask)
    
    def forward(self, x: torch.Tensor, return_weights: bool = False):
        """
        Forward pass with optional Flash Attention support.
        
        Args:
            x: [batch, seq_len, d_model]
            return_weights: Return attention weights (not compatible with flash)
        
        Returns:
            output: [batch, seq_len, d_model]
            attn_weights (optional): [batch, n_heads, seq_len, seq_len]
        """
        B, T, C = x.size()
        
        # QKV projection
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        
        # Reshape for multi-head: [B, T, n_heads, d_k] → [B, n_heads, T, d_k]
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention computation
        if self.use_flash and not return_weights:
            # Flash Attention: memory-efficient, faster
            # Requires PyTorch 2.0+
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=True
            )
        else:
            # Manual attention with causal mask
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
            scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
            attn = F.softmax(scores, dim=-1)
            attn = self.attn_dropout(attn)
            out = attn @ v
        
        # Concatenate heads: [B, n_heads, T, d_k] → [B, T, d_model]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        out = self.resid_dropout(self.proj(out))
        
        if return_weights and not self.use_flash:
            return out, attn
        return out
    
    def count_parameters(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_flops(self, seq_len: int, batch_size: int = 1) -> dict:
        """
        Estimate FLOPs for a forward pass.
        
        Returns breakdown by operation type.
        """
        # QKV projection: 3 × d_model² × seq_len × batch
        qkv_flops = 3 * self.d_model * self.d_model * seq_len * batch_size
        
        # Attention scores: n_heads × 2 × d_k × seq_len² × batch
        # (2 for multiply-accumulate)
        attn_flops = self.n_heads * 2 * self.d_k * seq_len * seq_len * batch_size
        
        # Softmax: approx 5 × n_heads × seq_len² × batch (exp, sum, div)
        softmax_flops = 5 * self.n_heads * seq_len * seq_len * batch_size
        
        # Value weighting: n_heads × 2 × d_k × seq_len² × batch
        value_flops = self.n_heads * 2 * self.d_k * seq_len * seq_len * batch_size
        
        # Output projection: d_model² × seq_len × batch
        out_flops = self.d_model * self.d_model * seq_len * batch_size
        
        total = qkv_flops + attn_flops + softmax_flops + value_flops + out_flops
        
        return {
            'qkv_projection': qkv_flops,
            'attention_scores': attn_flops,
            'softmax': softmax_flops,
            'value_weighting': value_flops,
            'output_projection': out_flops,
            'total': total,
            'total_gflops': total / 1e9,
        }


# ============================================================
# Utility: Attention Visualization Helper
# ============================================================

def visualize_attention(weights: torch.Tensor, tokens: list = None):
    """
    Print a text-based attention heatmap.
    
    Args:
        weights: [seq_len, seq_len] attention weights for a single head
        tokens: Optional list of token strings for labeling
    """
    weights = weights.detach().cpu()
    T = weights.size(0)
    
    labels = tokens if tokens else [f"T{i}" for i in range(T)]
    max_label_len = max(len(l) for l in labels)
    
    print(f"\n{' ' * (max_label_len + 2)}", end="")
    for label in labels:
        print(f"{label:>5}", end="")
    print()
    
    for i, label in enumerate(labels):
        print(f"{label:>{max_label_len}s}  ", end="")
        for j in range(T):
            # Use block characters for intensity
            val = weights[i, j].item()
            if val > 0.7:
                char = "███"
            elif val > 0.4:
                char = "▓▓▓"
            elif val > 0.15:
                char = "▒▒▒"
            elif val > 0.05:
                char = "░░░"
            else:
                char = "   "
            print(char, end="")
        print()


def compare_attention_complexity(seq_lengths: list, d_model: int = 768, 
                                  n_heads: int = 12):
    """
    Show how attention cost scales quadratically with sequence length.
    This is the famous 'quadratic bottleneck' of transformers.
    """
    print(f"\n{'='*60}")
    print(f"Attention Complexity Analysis")
    print(f"d_model={d_model}, n_heads={n_heads}")
    print(f"{'='*60}")
    print(f"{'Seq Len':>8} {'Total FLOPs':>14} {'GFLOPs':>10} {'Attn Matrix':>12}")
    print("-" * 50)
    
    attn = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
    
    for seq_len in seq_lengths:
        flops = attn.get_flops(seq_len)
        matrix_size = seq_len * seq_len * 4 / (1024 * 1024)  # MB, float32
        print(f"{seq_len:>8} {flops['total']:>14,} {flops['total_gflops']:>10.2f} {matrix_size:>10.2f} MB")


# ============================================================
# Complete Test Suite
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Chapter 3: The Attention Mechanism")
    print("=" * 70)
    
    # 1. Simplified Attention Demo
    print("\n" + "=" * 70)
    print("VIDEO 14: Simplified Attention")
    print("=" * 70)
    demonstrate_simplified_attention()
    
    # 2. Self-Attention with QKV
    print("\n" + "=" * 70)
    print("VIDEO 15: Self-Attention with Q, K, V")
    print("=" * 70)
    
    batch_size, seq_len, d_model = 2, 8, 768
    x = torch.randn(batch_size, seq_len, d_model)
    
    self_attn = SelfAttention(d_model=d_model, d_k=64)
    out, weights = self_attn(x)
    print(f"\nInput shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Weight shape: {weights.shape}")
    print(f"Parameters:   {sum(p.numel() for p in self_attn.parameters()):,}")
    
    # 3. Causal Self-Attention
    print("\n" + "=" * 70)
    print("VIDEO 16: Causal Self-Attention")
    print("=" * 70)
    
    causal_attn = CausalSelfAttention(d_model=768, n_heads=12)
    out = causal_attn(x)
    print(f"\nInput shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in causal_attn.parameters()):,}")
    
    # Verify causality: output at position i should not depend on input at position j > i
    x_test = torch.randn(1, 5, 768)
    out_full, weights = causal_attn(x_test, return_weights=True)
    
    # Check upper triangle is zero (or near-zero due to masking)
    upper_triangle = weights[0, 0].triu(diagonal=1)
    is_causal = torch.allclose(upper_triangle, torch.zeros_like(upper_triangle))
    print(f"Causal mask working: {is_causal}")
    
    # Visualize
    print(f"\nAttention pattern (head 0):")
    visualize_attention(weights[0, 0])
    
    # 4. Multi-Head Attention
    print("\n" + "=" * 70)
    print("VIDEO 17-18: Multi-Head Attention")
    print("=" * 70)
    
    mha = MultiHeadAttention(d_model=768, n_heads=12)
    out = mha(x)
    print(f"\nInput shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {mha.count_parameters():,}")
    
    # FLOP analysis
    print(f"\nParameter breakdown:")
    print(f"  QKV projection:  {768 * 3 * 768:,}")
    print(f"  Output projection: {768 * 768:,}")
    print(f"  Total: {mha.count_parameters():,}")
    
    # Complexity analysis
    compare_attention_complexity([128, 256, 512, 1024, 2048])
    
    # 5. Flash Attention availability
    print(f"\n{'='*70}")
    print(f"Flash Attention available: {hasattr(F, 'scaled_dot_product_attention')}")
    
    print(f"\n{'='*70}")
    print("✓ All attention mechanisms implemented and tested!")
    print("=" * 70)
