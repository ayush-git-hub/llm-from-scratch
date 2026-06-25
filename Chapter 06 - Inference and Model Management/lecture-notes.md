# Chapter 6: Inference and Model Management

---

## Video 29: Temperature Scaling in Large Language Models

### Overview
This video explains temperature scaling — a technique for controlling the randomness/creativity of LLM text generation. It's one of the most important hyperparameters for generation quality.

### The Temperature Parameter

Temperature (T) controls how "sharp" the probability distribution is:

```
P(w_i) = exp(z_i / T) / sum_j(exp(z_j / T))
```

Where z_i are the logits (raw model outputs).

### Effect of Temperature

| Temperature | Effect | Use Case |
|-------------|--------|----------|
| **T → 0** | Deterministic, always picks highest probability | Coding, math, when precision matters |
| **T = 0.7-1.0** | Balanced, natural text | General conversation, writing |
| **T > 1.0** | More random, creative | Brainstorming, creative writing |
| **T → ∞** | Uniform random, incoherent | Never use this |

### Visual Intuition

```
Original logits:  [2.0, 1.0, 0.5, 0.1] for tokens [A, B, C, D]

T = 0.1 (deterministic):
  Scores become [20, 10, 5, 1] → softmax ≈ [1.0, 0, 0, 0]
  → Almost always picks "A"

T = 1.0 (balanced):
  Scores stay [2, 1, 0.5, 0.1] → softmax ≈ [0.55, 0.24, 0.14, 0.07]
  → Favors "A" but allows variety

T = 2.0 (creative):
  Scores become [1, 0.5, 0.25, 0.05] → softmax ≈ [0.37, 0.27, 0.21, 0.15]
  → Much more uniform, more surprising choices
```

### Implementation

```python
def apply_temperature(logits, temperature):
    """
    Scale logits by temperature before softmax.
    
    temperature < 1: more focused, less random
    temperature = 1: no change
    temperature > 1: more random, more creative
    """
    return logits / temperature

# In generation:
next_logits = logits[0, -1, :] / temperature
probs = F.softmax(next_logits, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

### Choosing Temperature

| Task | Recommended T |
|------|--------------|
| Code generation | 0.2 - 0.5 |
| Factual Q&A | 0.3 - 0.7 |
| General chat | 0.7 - 1.0 |
| Creative writing | 0.8 - 1.2 |
| Brainstorming | 1.0 - 1.5 |

### Important Takeaways
- Temperature divides logits before softmax: lower = more focused, higher = more random
- T=0 gives greedy decoding (always pick highest probability)
- T=1.0 is "neutral" — uses model's raw probabilities
- Temperature is the most important generation hyperparameter
- Different tasks benefit from different temperature values

---

## Video 30: Top-k Sampling in Large Language Models

### Overview
This video covers top-k sampling and its extension top-p (nucleus sampling) — techniques for improving generation quality by filtering out unlikely tokens.

### The Problem: The Tail of the Distribution

The vocabulary has 50,000+ tokens, but most are irrelevant at any given position:

```
"The cat sat on the..."
Likely next tokens: "mat", "floor", "chair", "bed", "sofa"
Unlikely: "quantum", "photosynthesis", "@#$%", "xyz123"
```

Sampling from the full distribution risks picking nonsensical tokens.

### Top-k Sampling

Only consider the k most likely tokens:

```python
def top_k_sampling(logits, k=50):
    # Keep only top-k tokens, set rest to -inf
    values, indices = torch.topk(logits, k)
    logits_filtered = torch.full_like(logits, float('-inf'))
    logits_filtered[indices] = logits[indices]
    
    # Sample from filtered distribution
    probs = F.softmax(logits_filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

**Example (k=3)**:
```
Original probs:  mat=0.31, floor=0.09, chair=0.04, bed=0.03, ... (50k more)
Top-3 probs:     mat=0.74, floor=0.21, chair=0.05 (renormalized)
→ Only sample from these 3
```

### Top-p (Nucleus) Sampling

Instead of fixed k, keep tokens until cumulative probability exceeds p:

```python
def top_p_sampling(logits, p=0.9):
    # Sort by probability
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    
    # Cumulative probabilities
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    
    # Find where cumsum exceeds p
    mask = cumsum > p
    # Keep at least 1 token
    mask[0] = False
    
    # Remove tokens beyond nucleus
    sorted_logits[mask] = float('-inf')
    
    # Sample
    probs = F.softmax(sorted_logits, dim=-1)
    idx = torch.multinomial(probs, num_samples=1)
    return sorted_indices[idx]
```

**Example (p=0.9)**:
```
Tokens by probability: mat(0.31), floor(0.09), chair(0.04), bed(0.03), ...
Cumulative:             0.31,      0.40,         0.44,        0.47, ...
At 0.90: includes mat, floor, chair, bed, sofa, table, ground, ... (~15 tokens)
→ Dynamic vocabulary size based on model confidence
```

### Top-k vs Top-p

| Aspect | Top-k | Top-p |
|--------|-------|-------|
| **How it works** | Fixed k most likely tokens | Dynamic: tokens until cumsum = p |
| **Vocabulary size** | Fixed (k) | Variable |
| **When model is confident** | Still uses k tokens | May use only 1-2 tokens |
| **When model is uncertain** | Still uses k tokens | May use many tokens |
| **Which is better?** | Simpler, predictable | More adaptive, generally preferred |

### Combining Temperature + Top-k/p

```python
def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    # 1. Apply temperature
    logits = logits / temperature
    
    # 2. Apply top-k
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[-1]] = float('-inf')
    
    # 3. Apply top-p
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        sorted_logits[cumsum > top_p] = float('-inf')
        logits[sorted_indices] = sorted_logits
    
    # 4. Sample
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
```

### Recommended Settings

| Use Case | Temperature | Top-k | Top-p |
|----------|------------|-------|-------|
| Maximum coherence | 0.3 | 5 | 0.5 |
| Balanced | 0.7 | 50 | 0.9 |
| Creative | 1.0 | None | 0.95 |
| Maximum creativity | 1.2 | None | 1.0 (disabled) |

### Important Takeaways
- Top-k restricts sampling to the k most likely tokens
- Top-p (nucleus) dynamically selects tokens until cumulative probability = p
- Top-p is generally preferred because it adapts to model confidence
- Temperature and top-k/p are used together: temperature first, then filter
- These techniques prevent the model from generating nonsensical tokens
- Different tasks need different sampling parameters

---

## Video 31: Saving and Loading LLM Model Weights using PyTorch

### Overview
This video covers how to persist trained models to disk and load them later — essential for any practical application.

### Saving Model Weights

#### Method 1: Save Full Model (Simple but Inflexible)

```python
# Save
torch.save(model, 'model_full.pt')

# Load (requires same class definition available)
model = torch.load('model_full.pt')
```

**Problems**: 
- Tied to exact code structure
- Breaks if class definition changes
- Saves entire Python object

#### Method 2: Save State Dict (Recommended)

```python
# Save only the weights (state dict)
torch.save(model.state_dict(), 'model_weights.pt')

# Load: create fresh model, then load weights
model = GPT2()  # Create new instance
model.load_state_dict(torch.load('model_weights.pt'))
```

**Advantages**:
- Only saves weights (smaller file)
- Flexible: can load into modified architecture
- Standard practice in PyTorch

### Complete Checkpoint (Weights + Optimizer + Training State)

```python
def save_checkpoint(model, optimizer, scheduler, step, loss, path):
    """Save everything needed to resume training."""
    torch.save({
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, path)

def load_checkpoint(model, optimizer, scheduler, path):
    """Resume training from checkpoint."""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    return checkpoint['step'], checkpoint['loss']
```

### File Sizes

| Component | GPT-2 Small | GPT-2 Medium |
|-----------|------------|-------------|
| State dict (.pt) | ~500 MB | ~1.4 GB |
| Full model (.pt) | ~500 MB | ~1.4 GB |
| FP16 weights | ~250 MB | ~700 MB |

### Best Practices

1. **Always save state_dict, not full model**
2. **Include metadata** (config, training step, loss) in checkpoints
3. **Save optimizer state** if you want to resume training
4. **Keep multiple checkpoints** (best + latest)
5. **Use .pt or .pth extension** (PyTorch convention)

### Loading on Different Devices

```python
# Save on GPU, load on CPU
checkpoint = torch.load('model.pt', map_location='cpu')
model.load_state_dict(checkpoint)

# Save on GPU 0, load on GPU 1
checkpoint = torch.load('model.pt', map_location='cuda:1')
```

### Important Takeaways
- Save `state_dict()` (weights only), not the full model
- Checkpoints should include: weights, optimizer, scheduler, step, loss
- Use `map_location` to load on different devices
- Keep both "best" and "latest" checkpoints
- Model files are large (~500MB for GPT-2 Small)

---

## Video 32: Loading Pre-trained Weights from OpenAI GPT-2

### Overview
This video shows how to load OpenAI's official GPT-2 weights into our from-scratch implementation. This lets us use a fully trained model without training from scratch.

### Why Load Pre-trained Weights?

Training GPT-2 from scratch requires:
- ~100 GPU-hours for Small (124M)
- Access to large datasets
- Significant compute budget

Loading pre-trained weights gives us a capable model instantly.

### How OpenAI's Weights are Distributed

OpenAI released weights in TensorFlow format. The `transformers` library provides convenient access:

```python
from transformers import GPT2LMHeadModel, GPT2Config

# Download pre-trained weights
model = GPT2LMHeadModel.from_pretrained('gpt2')  # ~500MB download
```

### Converting to Our Format

Our model has the same architecture but potentially different parameter names:

```python
def load_pretrained_weights(our_model, model_name='gpt2'):
    """
    Load OpenAI's pre-trained weights into our model.
    
    Maps HuggingFace parameter names to our naming convention.
    """
    from transformers import GPT2LMHeadModel
    
    # Load official model
    pretrained = GPT2LMHeadModel.from_pretrained(model_name)
    pretrained_state = pretrained.state_dict()
    
    # Map names: transformers → our naming
    mapping = {
        'transformer.wte.weight': 'token_embedding.weight',
        'transformer.wpe.weight': 'position_embedding.weight',
        'transformer.ln_f.weight': 'ln_final.weight',
        'transformer.ln_f.bias': 'ln_final.bias',
        'lm_head.weight': 'lm_head.weight',
    }
    
    # Map transformer blocks
    for i in range(12):
        mapping.update({
            f'transformer.h.{i}.ln_1.weight': f'blocks.{i}.ln1.weight',
            f'transformer.h.{i}.ln_1.bias': f'blocks.{i}.ln1.bias',
            f'transformer.h.{i}.attn.c_attn.weight': f'blocks.{i}.attn.qkv.weight',
            f'transformer.h.{i}.attn.c_proj.weight': f'blocks.{i}.attn.proj.weight',
            f'transformer.h.{i}.ln_2.weight': f'blocks.{i}.ln2.weight',
            f'transformer.h.{i}.ln_2.bias': f'blocks.{i}.ln2.bias',
            f'transformer.h.{i}.mlp.c_fc.weight': f'blocks.{i}.ffn.net.0.weight',
            f'transformer.h.{i}.mlp.c_fc.bias': f'blocks.{i}.ffn.net.0.bias',
            f'transformer.h.{i}.mlp.c_proj.weight': f'blocks.{i}.ffn.net.2.weight',
            f'transformer.h.{i}.mlp.c_proj.bias': f'blocks.{i}.ffn.net.2.bias',
        })
    
    # Load mapped weights
    our_state = our_model.state_dict()
    
    for hf_name, our_name in mapping.items():
        if hf_name in pretrained_state and our_name in our_state:
            # Handle transpose differences (HuggingFace uses different conventions)
            param = pretrained_state[hf_name]
            if param.shape != our_state[our_name].shape:
                param = param.T
            our_state[our_name] = param
    
    our_model.load_state_dict(our_state)
    print(f"Loaded pre-trained weights from {model_name}")
    
    return our_model
```

### Using Our GPT-2 with Pre-trained Weights

```python
# 1. Create model
from code_ch4 import GPT2

model = GPT2(vocab_size=50257, n_layer=12, n_head=12, n_embd=768)

# 2. Load pre-trained weights
model = load_pretrained_weights(model, 'gpt2')

# 3. Generate text
model.eval()
prompt = "The future of artificial intelligence"
input_ids = tokenizer.encode(prompt)
input_tensor = torch.tensor([input_ids])

with torch.no_grad():
    output = model.generate(input_tensor, max_new_tokens=50, temperature=0.8)

print(tokenizer.decode(output[0].tolist()))
```

### Available Pre-trained Models

| Model | Parameters | Size |
|-------|-----------|------|
| `gpt2` | 124M | ~500MB |
| `gpt2-medium` | 350M | ~1.4GB |
| `gpt2-large` | 774M | ~3GB |
| `gpt2-xl` | 1.5B | ~6GB |

### Important Takeaways
- Loading pre-trained weights gives a capable model without training
- Need to map parameter names between different implementations
- HuggingFace's `transformers` library provides easy access
- Our from-scratch model can use official weights with name mapping
- Pre-trained GPT-2 generates surprisingly good text
- This is the foundation for fine-tuning (next chapters)

---

*End of Chapter 6 — Next: Chapter 7 covers Classification Fine-tuning (Videos 33-36)*
