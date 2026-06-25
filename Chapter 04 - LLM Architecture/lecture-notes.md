# Chapter 4: LLM Architecture

---

## Video 19: Birds Eye View of the LLM Architecture

### Overview
This video presents the complete architecture of a GPT-style LLM at a high level, showing how all components fit together. It serves as a map before we dive into each component.

### The Complete GPT Architecture

```
Input Tokens
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                  INPUT EMBEDDINGS                           │
│  Token Embedding + Positional Embedding                      │
│  [batch, seq_len] → [batch, seq_len, d_model]               │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│              TRANSFORMER BLOCK × N_layers                   │
│                                                              │
│  ┌───────────────────────────────────────────────────────┐  │
│  │  1. Layer Normalization (Pre-LN)                       │  │
│  │     input_norm = LayerNorm(x)                          │  │
│  │                                                        │  │
│  │  2. Multi-Head Causal Self-Attention                   │  │
│  │     attn_out = Attention(input_norm)                   │  │
│  │                                                        │  │
│  │  3. Residual Connection (Add)                          │  │
│  │     x = x + attn_out                                   │  │
│  │                                                        │  │
│  │  4. Layer Normalization (Pre-LN)                       │  │
│  │     input_norm = LayerNorm(x)                          │  │
│  │                                                        │  │
│  │  5. Feed-Forward Network (FFN)                         │  │
│  │     ffn_out = GELU(x · W1 + b1) · W2 + b2            │  │
│  │                                                        │  │
│  │  6. Residual Connection (Add)                          │  │
│  │     x = x + ffn_out                                    │  │
│  └───────────────────────────────────────────────────────┘  │
│                                                              │
│  Repeat N times (12 for GPT-2 Small)                        │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│              FINAL LAYER NORMALIZATION                        │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│              OUTPUT PROJECTION                                │
│  Linear layer: d_model → vocab_size                          │
│  (shares weights with token embedding)                       │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Logits over vocabulary → Softmax → Next Token Probabilities
```

### Three Key Operations in Each Block

Every transformer block contains:

1. **Attention** (communication between tokens)
   - "Who should I talk to?"
   - Enables context-aware representations

2. **Feed-Forward Network** (computation on each token)
   - "What should I think about what I learned?"
   - Processes attended information independently

3. **Layer Normalization + Residual Connections** (stabilization)
   - "Let's keep training stable"
   - Enables deep networks (12+ layers)

### GPT-2 Small Specifications

| Component | Configuration |
|-----------|--------------|
| Layers | 12 |
| Attention heads | 12 |
| d_model | 768 |
| d_head | 64 |
| FFN intermediate dim | 3072 (4 × 768) |
| Vocabulary size | 50,257 |
| Max sequence length | 1,024 |
| **Total parameters** | **124 million** |

### Why This Architecture Works

The repeating pattern of (attention + FFN) × N builds increasingly sophisticated representations:
- **Early layers**: Learn syntax, word categories, local patterns
- **Middle layers**: Learn relationships, coreference, semantics
- **Late layers**: Learn high-level meaning, task-specific features

### Important Takeaways
- The GPT architecture is: Embedding → [Norm → Attention → Add → Norm → FFN → Add] × 12 → Norm → Output
- Two main operations per block: attention (communication) and FFN (computation)
- LayerNorm and residuals enable training at depth
- The architecture is remarkably simple — the magic is in the scale and training
- GPT-2 Small: 12 layers, 12 heads, 768 dimensions, 124M parameters

---

## Video 20: Layer Normalization in the LLM Architecture

### Overview
This video explains Layer Normalization — a critical technique for training deep neural networks. Without it, transformers deeper than a few layers become unstable and untrainable.

### The Problem: Internal Covariate Shift

During training, the distribution of layer inputs changes constantly as previous layers' parameters update:

```
Layer 1 output: mean ≈ 0.5, std ≈ 2.0 (at step 100)
Layer 1 output: mean ≈ 3.0, std ≈ 0.5 (at step 1000)
                ↑
        Layer 2 must adapt to these changing inputs!
```

This makes training unstable, especially in deep networks where the problem compounds across layers.

### What is Layer Normalization?

LayerNorm normalizes **across the feature dimension** for EACH sample independently:

```python
# For a single token's vector x ∈ R^d_model:
mean = x.mean()           # Average across all features
var = x.var(unbiased=False)  # Variance across all features

# Normalize
x_norm = (x - mean) / sqrt(var + ε)

# Scale and shift (learnable parameters)
output = γ * x_norm + β
```

**Key properties**:
- Normalizes each sample independently (not across batch)
- Learnable scale (γ) and shift (β) parameters per feature
- ε (small constant) prevents division by zero

### LayerNorm vs BatchNorm

| Aspect | BatchNorm | LayerNorm |
|--------|-----------|-----------|
| **Normalizes across** | Batch dimension | Feature dimension |
| **Requires** | Large batch size | No minimum batch size |
| **Used in** | CNNs, early transformers | Modern LLMs (GPT, LLaMA) |
| **Training/Inference** | Different behavior | Same behavior |
| **Statistics** | Batch mean/var | Sample mean/var |

**Why LayerNorm for LLMs?**
1. Works with any batch size (even batch_size = 1)
2. Same behavior during training and inference
3. More stable for sequential data

### Where LayerNorm is Applied (Pre-LN vs Post-LN)

#### Pre-LayerNorm (GPT-2 uses this — more stable)
```
x = x + Attention(LayerNorm(x))
x = x + FFN(LayerNorm(x))
```

#### Post-LayerNorm (Original Transformer — harder to train)
```
x = LayerNorm(x + Attention(x))
x = LayerNorm(x + FFN(x))
```

**Pre-LN is now standard** because:
- Easier to train deep networks (no gradient vanishing)
- No need for learning rate warmup tricks
- Better performance in practice

### Mathematical Formulation

```python
class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))   # Scale
        self.beta = nn.Parameter(torch.zeros(d_model))   # Shift
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        
        # Compute mean and var across last dimension (features)
        mean = x.mean(dim=-1, keepdim=True)      # [batch, seq, 1]
        var = x.var(dim=-1, unbiased=False, keepdim=True)  # [batch, seq, 1]
        
        # Normalize
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        
        # Scale and shift
        return self.gamma * x_norm + self.beta
```

### Why γ and β are Learned

After normalization, all features have mean=0 and std=1. But the model might need:
- Different scales for different features → γ handles this
- Non-zero mean → β handles this

These are small (d_model parameters each) but important for expressiveness.

### Important Takeaways
- LayerNorm normalizes per-sample across features — stabilizes training
- Pre-LN (normalization before attention/FFN) is standard in modern LLMs
- LayerNorm uses learnable scale (γ) and shift (β) parameters
- Without LayerNorm, deep transformers (12+ layers) are untrainable
- γ is initialized to 1, β to 0 — starts as "pure normalization"

---

## Video 21: GELU Activation Function in the LLM Architecture

### Overview
This video covers the GELU (Gaussian Error Linear Unit) activation function — why it's used in GPT instead of ReLU, and how it works.

### Why Do We Need Activation Functions?

Without non-linear activations, a neural network would just be a series of linear transformations:
```
Linear(Linear(Linear(x))) = W3 · W2 · W1 · x = W_combined · x
→ Still just a linear function!
```

Activations introduce non-linearity, allowing the model to learn complex patterns.

### ReLU (Rectified Linear Unit)

The most common activation:
```
ReLU(x) = max(0, x)
```

**Problems with ReLU**:
- **Dead ReLU**: Neurons can permanently output 0 (gradient = 0, never recovers)
- **Not smooth at 0**: Gradient abruptly changes
- **No negative values**: Information in negative range is lost

### GELU (Gaussian Error Linear Unit)

Used in GPT-2, BERT, and modern transformers:

```
GELU(x) = x · Φ(x) = x · ½[1 + erf(x/√2)]
```

Where Φ(x) is the cumulative distribution function of the standard normal distribution.

**Approximation** (used in practice):
```
GELU(x) ≈ 0.5 · x · (1 + tanh[√(2/π) · (x + 0.044715 · x³)])
```

Or the simpler PyTorch implementation:
```python
def gelu(x):
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))
```

### Comparing Activations

```
ReLU:     ────┐         (hard threshold at 0)
              └────────

GELU:     ────╮         (smooth, probabilistic)
                ╰───────
              
GELU properties:
- Smooth everywhere (differentiable)
- Allows small negative values (not dead)
- "Probabilistic": output is x weighted by "probability x > 0"
- Better gradient flow than ReLU
```

### Why GELU Over ReLU?

| Property | ReLU | GELU |
|----------|------|------|
| Smooth | No (kink at 0) | Yes |
| Negative values | Hard zero | Small negative allowed |
| Dead neurons | Common | Rare |
| Performance | Good | Better for transformers |
| Used in | CNNs, older NLP | GPT-2, BERT, modern LLMs |

**Empirical finding**: GELU consistently outperforms ReLU in transformer architectures, likely because:
1. The smoothness helps optimization
2. Allowing small negative values preserves more information
3. The "probabilistic" nature matches the stochastic nature of language

### Where GELU is Used

In the Feed-Forward Network (FFN) of each transformer block:
```
FFN(x) = GELU(x · W1 + b1) · W2 + b2
         ↑↑↑↑
      Activation here!
```

### Important Takeaways
- GELU is a smooth, probabilistic activation function
- ReLU is simpler but causes dead neurons and information loss
- GELU allows small negative values and has smooth gradients
- GPT-2 uses GELU in the FFN of every transformer block
- The choice of activation affects training dynamics and final performance

---

## Video 22: Shortcut Connections in the LLM Architecture

### Overview
This video explains residual (shortcut) connections — the technique that makes training very deep neural networks possible. Without residuals, gradients vanish before reaching early layers.

### The Vanishing Gradient Problem

In a deep network, gradients must propagate backward through many layers:
```
Loss ← Layer 12 ← Layer 11 ← ... ← Layer 1 ← Input

Gradient at Layer 1 = Gradient at Loss × (product of 11 Jacobian matrices)
                    ≈ 0.9^11 ≈ 0.31  (assuming each layer attenuates by 10%)
                    ≈ 0.5^11 ≈ 0.0005 (worse case)
```

Early layers get tiny gradients → barely learn → model underperforms.

### The Residual Connection Solution

Proposed in "Deep Residual Learning for Image Recognition" (He et al., 2015):

```
Instead of: output = layer(x)
Use:        output = x + layer(x)   ← the "shortcut" or "skip connection"
```

The gradient can now flow directly through the "+" operation:
```
∂output/∂x = 1 + ∂layer(x)/∂x

Even if ∂layer(x)/∂x ≈ 0, we still have ∂output/∂x ≈ 1!
```

**Analogy**: A highway with regular roads (the layer) and an express lane (the shortcut). Traffic (gradients) always has a fast path.

### Residuals in Transformers

Each transformer block has TWO residual connections:

```python
# Block 1: Attention with residual
x = x + Attention(LayerNorm(x))   ← Residual #1

# Block 2: FFN with residual  
x = x + FFN(LayerNorm(x))          ← Residual #2
```

### Why Two Residuals?

Without residuals, a 12-layer transformer would need gradients to flow through:
- 12 attention layers
- 12 FFN layers
- 24 layer norms

With residuals, gradients have a direct path from output to input:
```
Layer 12 output = Layer 11 output + FFN(LayerNorm(Layer 11 output))
                = [Layer 10 output + ...] + FFN(...)
                = ...
                = Input + sum of all block contributions
```

The final output is the **input plus the sum of all layer contributions**:
```
Output = Input + ΔAttention₁ + ΔFFN₁ + ΔAttention₂ + ΔFFN₂ + ... + ΔAttention₁₂ + ΔFFN₁₂
```

Each layer learns a **residual** (a small modification), not a complete transformation. This is much easier to learn!

### Residual Scaling in Deep Models

Some architectures (like GPT-3) scale residuals to prevent growth:
```python
# Optional: scale residual contributions in deep networks
x = x + (1/√2) * Attention(LayerNorm(x))  # Pre-LNGPT style
```

But standard GPT-2 uses simple addition without scaling.

### Important Takeaways
- Residual connections create "gradient highways" — direct paths for gradient flow
- Each transformer block has two: one after attention, one after FFN
- Output = Input + sum of all residual contributions
- Residuals make training networks with 12+ layers feasible
- Without residuals, deep transformers would be untrainable
- The "+" operation is trivial but transformative for deep learning

---

## Video 23: Coding the Entire LLM Transformer Block

### Overview
This video assembles all components into a complete transformer block — the repeating unit of GPT. We'll implement it exactly as specified in the GPT-2 paper.

### Transformer Block Components

```
Input: x (shape: [batch, seq, d_model])
  │
  ├──→ LayerNorm(x)
  │       │
  │       ▼
  │    CausalSelfAttention
  │       │
  │       ▼
  │    attn_output
  │       │
  └──→ x + attn_output  ← Residual connection
  │       │
  │       ▼
  ├──→ LayerNorm(x)
  │       │
  │       ▼
  │    FeedForward
  │       │
  │       ▼
  │    ffn_output
  │       │
  └──→ x + ffn_output  ← Residual connection
  │       │
  ▼       ▼
Output: x (shape: [batch, seq, d_model])
```

### The Feed-Forward Network (FFN)

```python
class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    
    Applied independently to each token position.
    Expands to 4× d_model, applies GELU, then compresses back.
    
    Formula: FFN(x) = GELU(x · W1 + b1) · W2 + b2
    
    Parameters:
      W1: [d_model, 4*d_model]  → expansion
      W2: [4*d_model, d_model]  → compression
    
    Total params: 4*d_model² + d_model² = 5*d_model²
                 = 5 × 768² = 2,949,120 for GPT-2
    """
    
    def __init__(self, d_model=768, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),   # Expansion
            nn.GELU(),                          # Activation
            nn.Linear(4 * d_model, d_model),   # Compression
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)  # [B, T, d_model]
```

**Why 4× expansion?**
- Provides enough capacity for non-linear transformations
- Standard choice in transformer literature
- Empirically works well; alternatives (2×, 8×) show worse performance

### Complete Transformer Block

```python
class TransformerBlock(nn.Module):
    """
    A single transformer block (decoder-only, Pre-LN).
    
    Contains:
      1. Causal self-attention with residual
      2. Feed-forward network with residual
    
    Both use Pre-LayerNorm for training stability.
    
    Parameters: ~5.3M (GPT-2 Small)
    """
    
    def __init__(self, d_model=768, n_heads=12, dropout=0.1, max_seq_len=1024):
        super().__init__()
        
        # Attention sub-layer
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len)
        
        # FFN sub-layer
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)
    
    def forward(self, x):
        # Attention with residual
        x = x + self.attn(self.ln1(x))
        
        # FFN with residual
        x = x + self.ffn(self.ln2(x))
        
        return x
```

### Parameter Count per Block

| Component | Parameters |
|-----------|-----------|
| Attention QKV | 3 × 768² = 1,769,472 |
| Attention output proj | 768² = 589,824 |
| FFN expansion | 768 × 3072 = 2,359,296 |
| FFN compression | 3072 × 768 = 2,359,296 |
| LayerNorm × 2 | 2 × 2 × 768 = 3,072 |
| **Total per block** | **~7,080,960** |

12 blocks: 12 × 7,080,960 ≈ 85M parameters (~68% of total)

### Important Takeaways
- A transformer block = Attention(residual) + FFN(residual), both with Pre-LN
- The FFN expands to 4× d_model, applies GELU, then compresses
- Each block preserves input shape: [B, T, d_model] → [B, T, d_model]
- Stacking 12 identical blocks (with different weights) creates depth
- Pre-LN + residuals + GELU together enable stable training of deep networks
- Each block has ~7M parameters (GPT-2 Small)

---

## Video 24: Coding the 124 Million Parameter GPT-2 Model

### Overview
This video assembles all components into the complete GPT-2 model — a 124 million parameter autoregressive language model implemented from scratch in PyTorch.

### Complete GPT-2 Architecture

```python
class GPT2(nn.Module):
    """
    Complete GPT-2 model from scratch.
    
    Architecture:
      - Token + Positional Embeddings
      - N × Transformer Blocks (Attention + FFN)
      - Final LayerNorm
      - Output Projection (shared with embedding)
    
    Total Parameters: ~124M (for n_layer=12)
    """
    
    def __init__(self, vocab_size=50257, n_positions=1024,
                 n_layer=12, n_head=12, n_embd=768, dropout=0.1):
        super().__init__()
        
        self.n_embd = n_embd
        
        # Input embeddings
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(n_positions, n_embd)
        self.dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, dropout, n_positions)
            for _ in range(n_layer)
        ])
        
        # Final layer norm
        self.ln_final = nn.LayerNorm(n_embd)
        
        # Output projection (language modeling head)
        # Shared weights with token_embedding
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        # Weight sharing: LM head uses same weights as token embedding
        self.token_embedding.weight = self.lm_head.weight
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """GPT-2 uses standard normal initialization with small std."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids):
        B, T = input_ids.shape
        
        # Embeddings
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(torch.arange(T, device=input_ids.device))
        x = self.dropout(tok_emb + pos_emb)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.ln_final(x)
        
        # Output logits
        logits = self.lm_head(x)  # [B, T, vocab_size]
        
        return logits
```

### Parameter Breakdown for GPT-2 Small (124M)

| Component | Parameters | Percentage |
|-----------|-----------|------------|
| Token embeddings | 50,257 × 768 = 38,597,376 | 31% |
| Position embeddings | 1,024 × 768 = 786,432 | 0.6% |
| 12 × Transformer blocks | 12 × 7,080,960 ≈ 84,971,520 | 68% |
| Final LayerNorm | 1,536 | ~0% |
| Output head | Shared with embeddings | 0% |
| **Total** | **~124,356,864** | **~124M** |

**Note**: The output head shares weights with token embeddings. Without sharing, there would be an additional 38M parameters (162M total).

### Weight Sharing (Tied Embeddings)

```python
# The same weight matrix is used for:
# 1. Input:  token_id → embedding vector
# 2. Output: vector → logits over vocabulary

self.lm_head.weight = self.token_embedding.weight  # Shared!
```

**Why share?**
- Reduces parameters by ~25%
- Input and output spaces are related (same vocabulary)
- Improved training stability
- Standard practice in NLP

### Weight Initialization

GPT-2 uses simple initialization:
- All weights: N(0, 0.02²) — small random values
- Biases: zeros
- LayerNorm γ: ones, β: zeros (default in PyTorch)

No fancy initialization needed — the depth and pre-LN make training stable.

### Generating Text (Forward Pass)

```python
def generate(model, prompt, max_new_tokens=50, temperature=1.0, device='cuda'):
    model.eval()
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], device=device)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Forward pass
            logits = model(input_tensor)
            
            # Get logits for last token
            next_token_logits = logits[0, -1, :] / temperature
            
            # Sample from distribution
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
            
            # Truncate if exceeds max context
            if input_tensor.size(1) > 1024:
                input_tensor = input_tensor[:, -1024:]
    
    return tokenizer.decode(input_tensor[0].tolist())
```

### Important Takeaways
- The complete GPT-2 is: Embedding → 12 × TransformerBlock → LayerNorm → Output
- Weight sharing between input embedding and output head saves ~25% parameters
- Simple N(0, 0.02) initialization works well with Pre-LN architecture
- GPT-2 Small has 124M parameters across 12 layers
- The forward pass takes token IDs and returns logits over the vocabulary
- This is a complete, working implementation of GPT-2 from scratch!

---

*End of Chapter 4 — Next: Chapter 5 covers Training and Evaluation (Videos 25-28)*
