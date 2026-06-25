# Chapter 3: The Attention Mechanism

---

## Video 13: Introduction to the Attention Mechanism in LLMs

### Overview
This video introduces the attention mechanism — the core innovation that makes transformers possible. Attention allows tokens to directly interact with each other, solving the information bottleneck problem of RNNs.

### Why Do We Need Attention?

#### The Problem with Fixed Representations

In an RNN, information from early tokens must flow through every intermediate hidden state:
```
"The cat sat on the mat and looked at the mouse"
 ↑                                            ↓
 h1→h2→h3→h4→h5→h6→h7→h8→h9→h10→h11→h12

For "mouse" to know about "cat", information traversed 10 states!
```

Information gets compressed and distorted along the way — the **information bottleneck**.

#### The Attention Solution

Attention creates **direct connections** between any two tokens:
```
Every token can directly "look at" every other token
"mouse" ←→ "cat" (direct connection, no intermediaries!)
```

**Analogy**: Reading a document, your eyes jump to relevant words. You don't re-read every preceding word to understand "it" — you look back at what "it" refers to.

### Core Idea: Query-Key-Value

Attention uses three roles for each token:

| Role | Question it answers | Analogy |
|------|---------------------|---------|
| **Query (Q)** | "What am I looking for?" | You searching for something |
| **Key (K)** | "What do I contain?" | Labels on items |
| **Value (V)** | "What information do I have?" | The actual content |

**Process**:
1. Each token creates a Query vector ("Here's what I need")
2. Each token creates a Key vector ("Here's what I offer")
3. **Match**: Compare Query with all Keys → attention scores
4. **Retrieve**: Weight Values by scores → get relevant information

### The Attention Score

The "compatibility" between a query and a key:

```
score(Q, K) = Q · K^T  (dot product)

High score → Query matches Key → pay attention!
Low score  → Query doesn't match → ignore
```

### Attention Visualization

```
"The cat sat on the mat"

Attention weights for "sat":
  The:  0.1  (low — "sat" doesn't strongly relate to "The")
  cat:  0.4  (high — cat is doing the sitting)
  sat:  0.2  (moderate — self-attention)
  on:   0.15 (moderate — preposition)
  the:  0.05 (low)
  mat:  0.1  (moderate — sitting on something)
```

The model learns which words to "pay attention to" for understanding each word.

### Types of Attention

| Type | Description | Used In |
|------|-------------|---------|
| **Self-Attention** | Tokens attend to other tokens in the SAME sequence | GPT, BERT |
| **Cross-Attention** | Tokens attend to a DIFFERENT sequence (e.g., encoder output) | T5, translation models |
| **Causal Attention** | Can only attend to previous positions (no looking ahead) | GPT (decoder-only) |
| **Bidirectional** | Can attend to all positions (past and future) | BERT (encoder-only) |

### Attention Enables Parallel Processing

Unlike RNNs which process tokens sequentially:
```
RNN:  h1 → h2 → h3 → h4 → h5  (5 steps, no parallelism)

Attention: All pairs computed simultaneously (1 step, fully parallel)
  Q × K^T = [[s11, s12, s13, s14, s15],
             [s21, s22, s23, s24, s25],
             ...]  (all computed at once on GPU!)
```

### Important Takeaways
- Attention eliminates the information bottleneck by creating direct token-to-token connections
- Query-Key matching determines which tokens are relevant to each other
- Self-attention means tokens attend to tokens in the same sequence
- Attention is fully parallelizable — GPUs love this!
- The attention mechanism is what makes transformers scalable to billions of parameters

---

## Video 14: Simplified Attention Mechanism — Coded from Scratch (No Trainable Weights)

### Overview
This video implements a simplified attention mechanism with NO trainable weights — just the core computation using random vectors. This reveals the pure attention mechanism without the complexity of learned projections.

### Simplified Attention: The Core Computation

Without Q, K, V weight matrices, we'll use the input vectors directly:

```
Input: X = [x1, x2, x3, x4]  (each xi is a vector)

1. Use xi directly as query, key, AND value
2. Attention scores: score(i,j) = xi · xj (dot product)
3. Normalize scores with softmax
4. Output for position i: weighted sum of all xj
```

This is "attention in its purest form" — measuring similarity between vectors.

### Step-by-Step Computation

#### Given Input
```python
import torch

# 4 tokens, each represented by a 3-dimensional vector
x = torch.tensor([
    [1.0, 0.0, 0.0],   # token 1
    [0.0, 1.0, 0.0],   # token 2
    [1.0, 1.0, 0.0],   # token 3 (similar to 1 and 2)
    [0.0, 0.0, 1.0],   # token 4 (different)
])
# Shape: [seq_len=4, d_model=3]
```

#### Step 1: Compute Attention Scores (dot products)
```python
# scores[i, j] = dot(x[i], x[j])
scores = x @ x.T

# Result:
#       t1   t2   t3   t4
# t1  [[1.0, 0.0, 1.0, 0.0],
# t2   [0.0, 1.0, 1.0, 0.0],
# t3   [1.0, 1.0, 2.0, 0.0],
# t4   [0.0, 0.0, 0.0, 1.0]]
```

**Observation**: Token 3 has high scores with both 1 and 2 (as expected — it's a combination). Token 4 is isolated.

#### Step 2: Scale (prevent softmax saturation)
```python
d_model = x.shape[-1]  # 3
scores = scores / (d_model ** 0.5)  # divide by sqrt(3)
```

**Why scale?**: Large dot products push softmax into extremely sharp regions (gradients vanish). Scaling by √d keeps values in a reasonable range.

#### Step 3: Apply Softmax (normalize to probabilities)
```python
attention_weights = torch.softmax(scores, dim=-1)

# Each row sums to 1.0
#       t1     t2     t3     t4
# t1  [0.50,  0.19,  0.31,  0.00],
# t2  [0.19,  0.50,  0.31,  0.00],
# t3  [0.23,  0.23,  0.54,  0.00],
# t4  [0.00,  0.00,  0.00,  1.00]
```

#### Step 4: Weighted Sum (apply attention to values)
```python
# Since we're using simplified attention, values = inputs
output = attention_weights @ x

# Each output is a weighted combination of all input vectors
# output[i] = sum_j (attention_weights[i,j] * x[j])
```

### What Just Happened?

Each token's output is a **weighted average of all input vectors**, where weights depend on similarity:
- Token 1's output ≈ 50% of token 1 + 31% of token 3 + 19% of token 2
- Token 3's output ≈ 54% of itself + 23% of token 1 + 23% of token 2
- Token 4's output = 100% of itself (it has nothing in common with others)

### The Attention Pattern Matrix

The attention weights form a matrix showing "who looks at whom":
```
        t1    t2    t3    t4
   t1   ████  ░░░░  █░░░  ░░░░    t1 looks mostly at itself and t3
   t2   ░░░░  ████  █░░░  ░░░░    t2 looks mostly at itself and t3
   t3   █░░░  █░░░  ████  ░░░░    t3 looks at t1 and t2 (it's a mix!)
   t4   ░░░░  ░░░░  ░░░░  ████    t4 is isolated, only looks at itself
```

### Why No Trainable Weights?

This simplified version shows that attention is fundamentally about:
1. **Measuring similarity** between vectors (dot product)
2. **Selecting relevant information** (softmax → weighted average)

The trainable Q, K, V projections (next video) just give the model flexibility to learn WHAT to attend to, rather than using raw input vectors.

### Important Takeaways
- Simplified attention uses dot products to measure similarity
- Softmax converts similarities to a probability distribution
- Output is a weighted average of input vectors
- The attention weight matrix shows which tokens interact
- Scaling (√d) is crucial for numerical stability
- Even without learned weights, attention can find meaningful patterns

---

## Video 15: Coding the Self-Attention Mechanism with Key, Query, and Value Matrices

### Overview
This video implements full self-attention with trainable Q, K, V projection matrices. This is the standard attention mechanism used in GPT, BERT, and all transformer models.

### Why Add Trainable Projections?

Simplified attention used raw input vectors for Q, K, V. This is limiting:
- The model must attend based on raw features
- Can't learn different "types" of attention

**With projections**: The model learns what aspects of tokens to use for:
- **Query**: "What should I look for?" (learned projection W_q)
- **Key**: "What should others look for in me?" (learned projection W_k)
- **Value**: "What information should I provide?" (learned projection W_v)

### Mathematical Formulation

```
Given input X ∈ R^(seq_len × d_model):

Q = X · W_q    where W_q ∈ R^(d_model × d_k)
K = X · W_k    where W_k ∈ R^(d_model × d_k)
V = X · W_v    where W_v ∈ R^(d_model × d_v)

Attention(Q, K, V) = softmax(Q · K^T / √d_k) · V

Output ∈ R^(seq_len × d_v)
```

In practice, d_k = d_v = d_model / num_heads (more on heads in the next videos).

### The Complete Self-Attention Computation

```python
import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    def __init__(self, d_model=768, d_k=64):
        super().__init__()
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_k, bias=False)  # d_v = d_k
        self.scale = d_k ** -0.5
    
    def forward(self, x):
        # x: [batch, seq_len, d_model]
        Q = self.W_q(x)  # [batch, seq_len, d_k]
        K = self.W_k(x)  # [batch, seq_len, d_k]
        V = self.W_v(x)  # [batch, seq_len, d_k]
        
        # Attention scores
        scores = Q @ K.transpose(-2, -1) * self.scale
        # [batch, seq_len, seq_len]
        
        # Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply attention to values
        output = attn_weights @ V
        # [batch, seq_len, d_k]
        
        return output, attn_weights
```

### Dimensions Walkthrough

```
Input:           [batch=2, seq=4, d_model=768]
                 ↓ W_q, W_k, W_v (768 → 64)
Q, K, V:         [batch=2, seq=4, d_k=64]
                 ↓ Q @ K^T
Scores:          [batch=2, seq=4, seq=4]
                 ↓ softmax
Attention:       [batch=2, seq=4, seq=4]
                 ↓ @ V
Output:          [batch=2, seq=4, d_k=64]
```

### Why Three Separate Projections?

Why not just one? Because Q, K, V serve different purposes:
- **Query** asks questions ("I need a verb, who has one?")
- **Key** provides labels ("I'm a verb — token 3!")
- **Value** carries content ("Here's what 'run' means")

Different projections let each role specialize.

### What the Model Learns

During training, the weight matrices learn:
- **W_q**: How to form good "questions" for finding relevant tokens
- **W_k**: How to represent tokens so relevant queries find them
- **W_v**: How to package information for delivery to other tokens

### Visualizing Attention Patterns

With learned projections, attention becomes more sophisticated:

```
"The cat sat on the mat"

Trained attention for "sat":
  The:  0.05  (article, not relevant)
  cat:  0.45  (subject — WHO sat)
  sat:  0.15  (self)
  on:   0.20  (preposition — WHERE)
  the:  0.05  (article)
  mat:  0.10  (object of preposition)
```

The model learns linguistic structure through attention!

### Important Takeaways
- Q, K, V are linear projections of the input — learned during training
- Q determines what to look for, K determines what can be found, V carries the information
- All three projections have the same output dimension (d_k)
- The attention output has shape [seq_len, d_k] — one vector per position
- Without the causal mask (next video), this is "full" or "bidirectional" attention

---

## Video 16: Causal Self-Attention Mechanism — Coded from Scratch

### Overview
This video implements **causal (masked) self-attention** — the key modification that makes GPT an autoregressive (left-to-right) model. The causal mask prevents tokens from "looking at the future."

### Why Causal Attention?

GPT generates text left-to-right:
```
"The cat sat..."
 ↑    ↑    ↑
 t1   t2   t3

When predicting t3 ("sat"), the model should ONLY see t1 and t2.
It must NOT see t4, t5, etc. (they haven't been generated yet!)
```

**During training**: We have the full text, but we must simulate the generation process. If the model sees future tokens during training, it will learn to "cheat" and won't work during generation.

### The Causal Mask

A triangular mask that blocks attention to future positions:

```
For sequence of length 4:

       t1    t2    t3    t4
  t1   [1     0     0     0]     t1 only attends to t1
  t2   [1     1     0     0]     t2 attends to t1, t2
  t3   [1     1     1     0]     t3 attends to t1, t2, t3
  t4   [1     1     1     1]     t4 attends to all
```

In practice, we use **-∞** (or a very large negative number) instead of 0, so that after softmax, masked positions become 0:

```python
mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
mask = mask.masked_fill(mask == 1, float('-inf'))
# [[0, -inf, -inf, -inf],
#  [0,    0, -inf, -inf],
#  [0,    0,    0, -inf],
#  [0,    0,    0,    0]]
```

### Causal Self-Attention Implementation

```python
import torch
import torch.nn as nn
import math

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=768, n_heads=12, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # 64 for GPT-2
        
        # Combined Q, K, V projection (more efficient than separate)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # Register causal mask as buffer (not a parameter)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(1024, 1024), diagonal=1).bool()
        )
    
    def forward(self, x):
        B, T, C = x.shape  # batch, seq_len, d_model
        
        # Compute Q, K, V together
        qkv = self.qkv(x)  # [B, T, 3*d_model]
        q, k, v = qkv.split(self.d_model, dim=2)
        
        # Reshape for multi-head: [B, T, n_heads, d_k] → [B, n_heads, T, d_k]
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # [B, n_heads, T, T]
        
        # Apply causal mask
        scores = scores.masked_fill(self.mask[:T, :T], float('-inf'))
        
        # Softmax
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = attn @ v  # [B, n_heads, T, d_k]
        
        # Reshape back: [B, n_heads, T, d_k] → [B, T, d_model]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final projection
        out = self.proj(out)
        out = self.dropout(out)
        
        return out
```

### Understanding the Masked Softmax

After adding -inf to future positions:
```
Scores before softmax:
[[0.0,  -inf,  -inf],      Softmax result:
 [0.5,   0.2,  -inf],  →    [[1.0,   0,     0   ],
 [0.1,   0.3,   0.8]]        [0.57,  0.43,  0   ],
                               [0.24,  0.32,  0.44]]
```

The -inf values become 0 after softmax — perfect masking!

### Causal vs Non-Causal Attention

| Aspect | Causal (GPT) | Non-Causal (BERT) |
|--------|-------------|-------------------|
| **Mask** | Upper triangle blocked | No mask |
| **Direction** | Left-to-right only | Bidirectional |
| **Use case** | Text generation | Understanding tasks |
| **Training** | Next-token prediction | Masked token prediction |
| **Positions accessible** | Past only | Past + Future |

### Why Causal Attention Matters for Training

During training with teacher forcing:
```python
Input:  [The, cat, sat, on, the, mat]
Target: [cat, sat, on, the, mat, <|end|>]

Position 0 ("The"): Can only attend to "The"
  → Predict "cat"
  
Position 1 ("cat"): Can attend to "The", "cat"
  → Predict "sat"
  
Position 2 ("sat"): Can attend to "The", "cat", "sat"
  → Predict "on"

# And so on...
```

Each position learns to predict the next token using ONLY past context — exactly what happens during generation!

### Important Takeaways
- Causal attention prevents tokens from looking at future positions
- Implemented with a triangular mask that sets future positions to -∞ before softmax
- This makes training match the generation process (no "cheating")
- The mask is applied to attention scores BEFORE softmax
- Causal attention is what makes GPT an autoregressive model
- Without this mask, the model couldn't generate text one token at a time

---

## Video 17: Multi-Head Attention Part 1 — Basics and Python Code

### Overview
This video introduces multi-head attention — running multiple attention computations in parallel, allowing the model to focus on different aspects simultaneously.

### The Intuition: Multiple Perspectives

Single attention is like one person's perspective. Multi-head attention is like a committee — each member focuses on different things:

```
Head 1: Subject-verb agreement ("cat" ↔ "sat")
Head 2: Pronoun resolution ("it" ↔ "cat")
Head 3: Adjective-noun modification ("lazy" ↔ "dog")
Head 4: Positional patterns (nearby words)
```

### How Multi-Head Attention Works

#### 1. Split Into Heads

```python
d_model = 768
n_heads = 12
d_k = d_model // n_heads  # 64 per head

# Input: [batch, seq, 768]
# Split into 12 heads: [batch, 12, seq, 64]
```

Each head operates on a 64-dimensional subspace of the 768-dimension embedding.

#### 2. Run Attention Independently Per Head

```python
for each head h in 1..12:
    Q_h = X @ W_qh    # [batch, seq, 64]
    K_h = X @ W_kh    # [batch, seq, 64]
    V_h = X @ W_vh    # [batch, seq, 64]
    
    head_output = Attention(Q_h, K_h, V_h)  # [batch, seq, 64]
```

#### 3. Concatenate and Project

```python
# Concatenate all heads
concat = [head_1, head_2, ..., head_12]  # [batch, seq, 768]

# Final linear projection
output = concat @ W_o  # [batch, seq, 768]
```

### Why Multiple Heads?

1. **Different representation subspaces**: Each head learns different types of relationships
2. **More expressive**: Single head limited to one attention pattern
3. **Empirically better**: 8-12 heads standard; more heads = better performance (to a point)

### Head Specialization (Observed in Research)

Studies of trained transformers show heads specialize:

| Head Type | What it learns | Example |
|-----------|---------------|---------|
| **Positional** | Attends to nearby tokens | Syntax parsing |
| **Syntactic** | Subject-verb matching | "cat" → "sat" |
| **Coreference** | Pronoun resolution | "it" → "the cat" |
| **Rare token** | Attends to rare/unknown words | Copying proper nouns |
| **Delimiter** | Attends to sentence boundaries | Periods, separators |

### Implementation (Combined QKV for Efficiency)

```python
import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=768, n_heads=12, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        # Single linear layer outputs Q, K, V concatenated
        # More efficient than 3 separate layers
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        B, T, C = x.shape
        
        # Compute Q, K, V: [B, T, 3*C] → 3 × [B, T, C]
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape to [B, n_heads, T, d_k]
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Attention: [B, heads, T, d_k] @ [B, heads, d_k, T] = [B, heads, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))
        
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        # Apply to values: [B, heads, T, T] @ [B, heads, T, d_k] = [B, heads, T, d_k]
        out = attn @ v
        
        # Concatenate heads: [B, heads, T, d_k] → [B, T, heads*d_k] = [B, T, C]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Final projection
        out = self.proj(out)
        out = self.dropout(out)
        
        return out
```

### Efficiency Note: Combined QKV

Instead of 3 separate Linear layers for Q, K, V:
```python
# Separate (less efficient):
self.W_q = nn.Linear(d_model, d_model)
self.W_k = nn.Linear(d_model, d_model)
self.W_v = nn.Linear(d_model, d_model)

# Combined (more efficient — single matrix multiply):
self.qkv = nn.Linear(d_model, 3 * d_model)
q, k, v = self.qkv(x).chunk(3, dim=-1)
```

### Important Takeaways
- Multi-head attention runs multiple attention operations in parallel
- Each head operates on a lower-dimensional subspace (d_k = d_model / n_heads)
- Different heads learn different types of relationships
- Heads are concatenated then projected back to d_model
- Combined QKV projection is more efficient than separate projections
- 12 heads × 64 dimensions = 768 dimensions (same as input)

---

## Video 18: Multi-Head Attention Part 2 — Entire Mathematics Explained

### Overview
This video provides a complete mathematical treatment of multi-head attention, including all matrix dimensions, parameter counts, and computational complexity.

### Complete Mathematical Formulation

#### Given
- Input: X ∈ R^(B×T×C) where B=batch, T=seq_len, C=d_model
- Number of heads: h
- Dimension per head: d_k = C / h

#### Step 1: QKV Projection

```
[Q|K|V] = X · W_qkv    where W_qkv ∈ R^(C × 3C)

Q = [Q|K|V][:, :, 0:C]     ∈ R^(B×T×C)
K = [Q|K|V][:, :, C:2C]    ∈ R^(B×T×C)
V = [Q|K|V][:, :, 2C:3C]   ∈ R^(B×T×C)
```

**Parameters**: 3C² = 3 × 768² = 1,769,472

#### Step 2: Reshape for Multi-Head

```
Q = reshape(Q, (B, T, h, d_k))  ∈ R^(B×T×h×d_k)
Q = transpose(Q, 1, 2)           ∈ R^(B×h×T×d_k)

Similarly for K, V.
```

#### Step 3: Attention Scores

```
S = (Q · K^T) / √d_k    ∈ R^(B×h×T×T)

For each head b and position i:
    S[b, h, i, j] = (Q[b, h, i] · K[b, h, j]) / √d_k
```

**FLOPs**: B × h × T × T × d_k = B × T² × C

The T² term is the famous "quadratic attention complexity"!

#### Step 4: Apply Causal Mask

```
M[i, j] = -∞  if j > i (future positions)
M[i, j] = 0   otherwise

S_masked = S + M    (broadcasted)
```

#### Step 5: Softmax

```
A = softmax(S_masked, dim=-1)    ∈ R^(B×h×T×T)

Properties:
- 0 ≤ A[b, h, i, j] ≤ 1
- sum_j A[b, h, i, j] = 1 (for non-masked positions)
- A[b, h, i, j] = 0 for j > i (causal)
```

#### Step 6: Weighted Sum (Apply to Values)

```
O = A · V    ∈ R^(B×h×T×d_k)

For each head and position:
    O[b, h, i] = Σ_j A[b, h, i, j] × V[b, h, j]
```

**FLOPs**: B × h × T × T × d_k = B × T² × C

#### Step 7: Concatenate Heads

```
O = transpose(O, 1, 2)           ∈ R^(B×T×h×d_k)
O = reshape(O, (B, T, h × d_k))  ∈ R^(B×T×C)
```

#### Step 8: Output Projection

```
Output = O · W_o    where W_o ∈ R^(C×C)

Output ∈ R^(B×T×C)
```

**Parameters**: C² = 768² = 589,824

### Total Parameters in Attention Layer

| Component | Formula | Value (GPT-2 Small) |
|-----------|---------|-------------------|
| QKV projection | 3 × C² | 1,769,472 |
| Output projection | C² | 589,824 |
| **Total** | **4 × C²** | **2,359,296** |

For 12 layers: 12 × 2,359,296 = 28,311,552 parameters (~23% of total)

### Computational Complexity Summary

| Operation | Complexity | For GPT-2 (T=1024, C=768) |
|-----------|-----------|---------------------------|
| QKV projection | O(B × T × C²) | Per token: 3 × 768² = 1.8M FLOPs |
| Attention scores | O(B × T² × C) | Per layer: 1024² × 768 = 805M FLOPs |
| Softmax | O(B × T² × h) | Negligible |
| Weighted sum | O(B × T² × C) | Per layer: 805M FLOPs |
| Output projection | O(B × T × C²) | Per token: 768² = 590K FLOPs |

**Total per forward pass**: ~28 × T × C² + 2 × T² × C × h FLOPs

For GPT-2 on a 1024-token sequence:
- ~1.6 billion FLOPs per forward pass
- Training with backprop: ~5 billion FLOPs per step

### Attention Complexity: The Quadratic Bottleneck

The T² term is why long sequences are expensive:

| Sequence Length | Attention FLOPs | Relative Cost |
|-----------------|----------------|---------------|
| 512 | 201M | 1× |
| 1,024 | 805M | 4× |
| 2,048 | 3.2B | 16× |
| 4,096 | 12.9B | 64× |
| 8,192 | 51.5B | 256× |

This is why:
- GPT-2 uses 1,024 token context
- GPT-4 uses techniques like sparse attention for 128K context
- Researchers develop linear attention alternatives

### Linear Attention Alternatives (Mentioned)

To address the T² bottleneck:
1. **Sparse Attention**: Only attend to nearby tokens (Longformer, BigBird)
2. **Linear Attention**: Kernel methods to reduce to O(T) (Performer, Linear Transformer)
3. **Flash Attention**: Memory-efficient implementation (not lower complexity, but faster)
4. **Sliding Window**: Fixed-size local attention + global tokens (Mistral)

### Important Takeaways
- Total attention parameters: 4 × d_model² per layer
- Attention complexity is O(T² × d_model) — quadratic in sequence length
- The Q @ K^T operation produces a T×T attention matrix — this is the bottleneck
- For T=1024, attention scores use ~4MB of memory per head (float32)
- Flash Attention provides 2-4× speedup by optimizing memory access patterns
- Understanding the math helps you diagnose performance issues and choose architectures

---

*End of Chapter 3 — Next: Chapter 4 covers the LLM Architecture (Videos 19-24)*
