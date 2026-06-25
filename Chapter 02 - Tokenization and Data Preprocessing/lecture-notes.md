# Chapter 2: Tokenization and Data Preprocessing

---

## Video 07: Code an LLM Tokenizer from Scratch in Python

### Overview
This video implements a basic tokenizer from scratch. Understanding tokenization is crucial because it's the bridge between human text and the numerical world of neural networks.

### What is Tokenization?

Tokenization is the process of splitting text into smaller units called **tokens**. It's the first step in processing text for an LLM.

**Example**:
```
"Hello world!" → ["Hello", " world", "!"]
```

### Types of Tokenization

| Method | How it works | Pros | Cons |
|--------|-------------|------|------|
| **Character-level** | Split into individual characters | tiny vocabulary, no OOV | long sequences, no word meaning |
| **Word-level** | Split on whitespace/punctuation | intuitive, meaningful units | huge vocabulary, OOV problem |
| **Subword (BPE)** | Merge frequent character pairs | balance of vocab size and meaning | requires training |

**BPE (Byte Pair Encoding)** is the dominant approach used by GPT, LLaMA, and virtually all modern LLMs.

### Building a Simple Tokenizer from Scratch

We'll build a minimal character-level tokenizer first, then extend to a basic BPE implementation.

#### The Tokenizer Interface

Every tokenizer needs:
1. **`encode(text)`**: Convert string → list of token IDs (integers)
2. **`decode(tokens)`**: Convert list of token IDs → string
3. **`train(corpus)`**: Learn the vocabulary from data (for BPE)

#### Vocabulary and Mappings

The **vocabulary** is the set of all unique tokens the model knows:
- GPT-2 vocabulary size: 50,257
- Each token has a unique integer ID
- Need two dictionaries: `token → id` (encoding) and `id → token` (decoding)

### Simple Character-Level Tokenizer

```python
# Vocabulary: all unique characters in the training data
vocab = sorted(set(text))  # e.g., ['\n', ' ', '!', 'A', 'B', ..., 'z']

# Mappings
tok2id = {ch: i for i, ch in enumerate(vocab)}
id2tok = {i: ch for i, ch in enumerate(vocab)}

# Encode: "Hi" → [45, 56]
# Decode: [45, 56] → "Hi"
```

**Limitations**:
- Sequence length equals character count (very long)
- No concept of words or subwords
- Model must learn spelling from scratch

### Simple Word-Level Tokenizer

```python
# Split on whitespace and punctuation
import re
tokens = re.findall(r'\w+|[^\w\s]', text)

# Vocabulary: all unique words/tokens
vocab = sorted(set(tokens))
```

**Limitations**:
- Vocabulary grows with corpus size (millions of unique words)
- Out-of-vocabulary (OOV) problem: unseen words can't be encoded
- No handling of typos or rare words

### The OOV Problem

What happens when the model encounters a word not in its vocabulary?
- Word-level: Must use `<UNK>` token → loses information
- Character-level: Can encode anything but sequences become very long
- **Subword (BPE)**: Can encode any word by breaking it into known pieces!

```
"unhappiness" → ["un", "happiness"]  (both in vocabulary)
"ChatGPTness" → ["Chat", "G", "PT", "ness"]  (known subwords)
```

### Important Takeaways
- Tokenization is the text → numbers conversion step
- Character-level is too granular; word-level has OOV problems
- Subword tokenization (BPE) provides the best balance
- The tokenizer is trained before the model and stays fixed
- GPT-2 uses BPE with a vocabulary of 50,257 tokens

---

## Video 08: The GPT Tokenizer — Byte Pair Encoding (BPE)

### Overview
This video dives deep into Byte Pair Encoding, the algorithm behind GPT's tokenizer. BPE starts with characters and iteratively merges the most frequent pairs to build a subword vocabulary.

### How BPE Works

#### Step 1: Initialize Vocabulary with Individual Characters
```
Corpus: "low low lower lowest"
Initial tokens (split by character): l o w </w> l o w </w> l o w e r </w> l o w e s t </w>
Vocabulary: {l, o, w, e, r, s, t, </w>}
```

`</w>` is a special "end of word" token that marks word boundaries.

#### Step 2: Count All Adjacent Pairs
```
(l, o): 4 times
(o, w): 4 times
(w, </w>): 2 times  (from "low")
(w, e): 2 times    (from "lower", "lowest")
(e, r): 1 time
(e, s): 1 time
...
```

#### Step 3: Merge the Most Frequent Pair
```
Most frequent: (l, o) with 4 occurrences
New token: "lo"
Updated vocabulary: {l, o, w, e, r, s, t, </w>, lo}
```

#### Step 4: Repeat Until Vocabulary Size is Reached
```
Iteration 2: merge (lo, w) → "low" (frequency 4)
Iteration 3: merge (w, e) → "we" (frequency 2)
Iteration 4: merge (we, r) → "wer" (frequency 1)
...
Continue for a predetermined number of merges (typically 10,000-50,000)
```

### BPE Tokenization Algorithm (Inference)

After training, to tokenize new text:
1. Split into characters (pre-tokenization)
2. Greedily apply learned merges in order
3. Result: sequence of subword tokens

```
Input: "lowering"
Step 1: l o w e r i n g </w>
Step 2: Apply merge "lo" → lo w e r i n g </w>
Step 3: Apply merge "low" → low e r i n g </w>
Step 4: No more merges possible for remaining
Result: ["low", "e", "r", "i", "n", "g", "</w>"]
```

### Byte-Level BPE (used by GPT-2)

Regular BPE has a problem: what about non-ASCII characters, emojis, or symbols?

**Solution**: Operate on **bytes** (0-255) instead of characters.
- Every possible character = 1 byte (ASCII) or multiple bytes (UTF-8)
- Base vocabulary = 256 byte values (guaranteed complete)
- No unknown characters ever!

```python
# "Hello" in UTF-8 bytes
text = "Hello"
bytes_rep = text.encode('utf-8')  # b'Hello' → [72, 101, 108, 108, 111]
```

GPT-2's tokenizer (`tiktoken`):
- Base vocabulary: 256 byte values
- Trained merges: ~50,000 merges
- Final vocabulary: 50,257 tokens

### Special Tokens

| Token | Purpose | Example |
|-------|---------|---------|
| `<\|endoftext\|>` | Document separator | GPT-2 uses this between documents |
| `<\|pad\|>` | Padding sequences | Make all sequences same length |
| `<\|unk\|>` | Unknown token | Fallback (rarely used in BPE) |
| `<\|bos\|>` | Beginning of sequence | Mark start |
| `<\|eos\|>` | End of sequence | Mark end |

### Using tiktoken (OpenAI's BPE Implementation)

```python
import tiktoken

# GPT-2's tokenizer
enc = tiktoken.get_encoding("gpt2")

# Encode
tokens = enc.encode("Hello world!")  # [15496, 995, 0]

# Decode
text = enc.decode(tokens)  # "Hello world!"

# See individual tokens
for t in tokens:
    print(f"{t}: {enc.decode([t])!r}")
# 15496: 'Hello'
# 995: ' world'
# 0: '!'
```

### Interesting Tokenization Quirks

```python
enc = tiktoken.get_encoding("gpt2")

# Numbers can split unexpectedly
enc.encode("100")      # [8178] — "100" is one token!
enc.encode("1000")     # [8178, 352] — "100" + "0"
enc.encode("10000")    # [8178, 298, 298] — "100" + "00"

# Capitalization matters
enc.encode("hello")    # [31373]
enc.encode("Hello")    # [15496] — different token!
enc.encode("HELLO")    # [13909, 3069] — two tokens!

# Spaces are part of tokens
enc.encode(" dog")     # [329] — leading space + "dog"
enc.encode("dog")      # [11602] — different token!
```

**Key Insight**: Tokenization affects model behavior! The same word with different capitalization becomes different tokens, so the model learns them separately.

### Important Takeaways
- BPE starts with bytes/characters and merges frequent pairs iteratively
- Byte-level BPE guarantees no unknown tokens (handles any Unicode)
- The vocabulary is "trained" on a corpus before model training
- GPT-2 uses 50,257 tokens; GPT-4 uses ~100,000
- Tokenization quirks affect model behavior (numbers, spaces, capitalization)
- In practice, use `tiktoken` or `transformers` tokenizers rather than rolling your own

---

## Video 09: Creating Input-Target Pairs using Python DataLoader

### Overview
This video implements the data loading pipeline for LLM training. We need to convert tokenized text into (input, target) pairs for the next-token prediction objective.

### The Training Objective: Next Token Prediction

For each position in the text, the model sees previous tokens and predicts the next one:

```
Input:  [The, cat, sat]      → Target: [on]
Input:  [The, cat, sat, on]  → Target: [the]
Input:  [The, cat, sat, on, the] → Target: [mat]
```

In practice, we process chunks efficiently using **sliding windows**.

### Sliding Window Approach

Instead of creating individual (input, target) pairs one by one, we:
1. Tokenize the entire dataset into one long sequence of token IDs
2. Slide a window of size `block_size + 1` across the sequence
3. For each window, the first `block_size` tokens are input, the last `block_size` are targets (shifted by 1)

```
Tokens: [t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, ...]

Window 0: input=[t0,t1,t2,t3,t4], target=[t1,t2,t3,t4,t5]
Window 1: input=[t1,t2,t3,t4,t5], target=[t2,t3,t4,t5,t6]
Window 2: input=[t2,t3,t4,t5,t6], target=[t3,t4,t5,t6,t7]
...
```

### Why This Matters

Each training example teaches the model multiple things:
- `input=[t0]` → predict `t1` (context length 1)
- `input=[t0,t1]` → predict `t2` (context length 2)
- ...up to the full block_size

This means **every example provides block_size training signals**, making training efficient.

### Creating a PyTorch Dataset

```python
from torch.utils.data import Dataset

class GPTDataset(Dataset):
    """
    Dataset for GPT-style next-token prediction.
    
    Creates sliding windows over tokenized text.
    Each sample is a (input, target) pair where target is
    input shifted by one position.
    """
    def __init__(self, token_ids: list[int], block_size: int):
        self.token_ids = token_ids
        self.block_size = block_size
    
    def __len__(self):
        # Number of possible sliding windows
        return len(self.token_ids) - self.block_size
    
    def __getitem__(self, idx):
        # Grab a chunk of (block_size + 1) tokens
        chunk = self.token_ids[idx : idx + self.block_size + 1]
        # Input is first block_size tokens, target is last block_size (shifted by 1)
        x = torch.tensor(chunk[:-1], dtype=torch.long)   # input
        y = torch.tensor(chunk[1:], dtype=torch.long)    # target
        return x, y
```

### Using DataLoader for Batching

```python
from torch.utils.data import DataLoader

dataset = GPTDataset(token_ids, block_size=128)
dataloader = DataLoader(
    dataset,
    batch_size=8,      # Process 8 sequences in parallel
    shuffle=True,      # Randomize order each epoch
    num_workers=4,     # Parallel data loading
    pin_memory=True,   # Faster GPU transfer
)

# Training loop
for batch_idx, (inputs, targets) in enumerate(dataloader):
    # inputs:  [batch_size, block_size]
    # targets: [batch_size, block_size]
    outputs = model(inputs)
    loss = criterion(outputs.view(-1, vocab_size), targets.view(-1))
    ...
```

### DataLoader Parameters Explained

| Parameter | Purpose | Recommendation |
|-----------|---------|----------------|
| `batch_size` | Samples per gradient update | 4-64 (depends on GPU memory) |
| `shuffle` | Randomize order | True for training, False for validation |
| `num_workers` | CPU processes for data loading | 2-8 (depends on CPU cores) |
| `pin_memory` | Faster CPU→GPU transfer | True when using CUDA |
| `drop_last` | Drop incomplete final batch | True (avoids batch size inconsistency) |

### Handling Variable-Length Sequences

For LLMs, we typically use **fixed-length blocks**:
- All sequences in a batch have the same length
- Achieved by either truncation or padding
- GPT-2 uses a fixed context window (1024 tokens)

```python
# Fixed block size approach (what GPT-2 does)
block_size = 1024

# Simply truncate or use sliding windows
# No padding needed if we process raw text in chunks
```

### Efficiency Considerations

1. **Pre-tokenize once**: Tokenize the entire dataset ahead of time, not in the Dataset
2. **Save tokenized data**: Avoid re-tokenizing on every run
3. **Use memory mapping**: For datasets larger than RAM
4. **Chunk loading**: Load data in chunks for very large datasets

```python
# Pre-tokenize and save
token_ids = enc.encode(entire_text)
torch.save(token_ids, "tokenized_data.pt")

# Load later
token_ids = torch.load("tokenized_data.pt")
```

### Important Takeaways
- LLM training uses next-token prediction: input → predict next token
- Sliding window creates (input, target) pairs efficiently
- Each window of size N provides N training signals
- PyTorch Dataset + DataLoader handles batching and shuffling
- Pre-tokenize and save data to avoid repeated processing
- batch_size is limited by GPU memory — tune for your hardware

---

## Video 10: What Are Token Embeddings?

### Overview
This video explains how tokens (integers) are converted into continuous vector representations called **embeddings**, which the neural network can process.

### The Problem

Tokens are integers (e.g., "Hello" = 15496). Neural networks can't directly process integers — they need continuous vectors.

```
"Hello" → 15496 → ??? → neural network
```

### The Solution: Embedding Layer

An **embedding** is a lookup table that maps each token ID to a dense vector:

```
vocabulary_size = 50,257
d_model = 768

Embedding table shape: [50257, 768]
                        ↑vocab    ↑vector dim

Token ID 15496 → lookup row 15496 → [0.23, -0.15, 0.88, ..., 0.02]
```

**Key properties**:
- Each token gets its own unique vector (learned during training)
- Similar tokens end up with similar vectors
- The embedding dimension (d_model = 768) is the same throughout the model
- Initialized randomly, learned through backpropagation

### Why Embeddings Work

1. **Semantic similarity**: Tokens with similar meanings get similar vectors
   - "king" - "man" + "woman" ≈ "queen" (classic word2vec example)
   
2. **Relationships**: Vector arithmetic captures linguistic relationships
   - "Paris" - "France" + "Italy" ≈ "Rome"

3. **Continuous space**: Enables smooth gradients for learning

### PyTorch Implementation

```python
import torch.nn as nn

# Embedding layer
embedding = nn.Embedding(
    num_embeddings=50257,  # Vocabulary size
    embedding_dim=768,      # Vector dimension (d_model)
)

# Forward pass
token_ids = torch.tensor([[15496, 11, 616]])  # [batch_size, seq_len]
embedded = embedding(token_ids)                # [batch_size, seq_len, 768]
```

### Embedding Weight Matrix

```python
# The embedding is just a lookup table
print(embedding.weight.shape)  # [50257, 768]

# You can access any token's embedding
hello_embedding = embedding.weight[15496]  # [768]
```

### Shared Input-Output Embeddings

GPT-2 uses the **same weight matrix** for:
1. **Input embedding** (token → vector at the start)
2. **Output projection** (vector → logits at the end)

```python
# At input: token_id → vector
x = embedding(token_ids)  # [batch, seq, 768]

# Model processes x...

# At output: vector → logits over vocabulary
# Uses the SAME embedding matrix transposed!
logits = output @ embedding.weight.T  # [batch, seq, 50257]
```

**Why share?**
- Reduces parameters by ~25%
- The input and output spaces are inherently related
- Improves training stability

### Embedding Visualization

After training, you can visualize embeddings:
- Use PCA or t-SNE to reduce 768-dim vectors to 2D
- Similar tokens cluster together
- You can see semantic relationships visually

### Important Takeaways
- Embeddings convert discrete tokens (integers) into continuous vectors
- Each token has a learned vector of dimension d_model (768 for GPT-2)
- Similar tokens end up with similar vector representations
- GPT-2 shares the embedding matrix between input and output
- The embedding layer is just a lookup table — simple but powerful
- These vectors are learned during training, not hand-crafted

---

## Video 11: The Importance of Positional Embeddings

### Overview
This video explains a critical problem: transformers have no built-in sense of word order, and how **positional embeddings** solve it.

### The Problem: Transformers Are Permutation-Invariant

Unlike RNNs (which process words sequentially), transformers process all tokens simultaneously. This means:

```
"The cat sat" and "sat cat The"
↑ Without position info, these look the same to the transformer!
```

The attention mechanism treats tokens as an **unordered set** by default. But word order matters:
- "The dog chased the cat" ≠ "The cat chased the dog"

### The Solution: Positional Embeddings

We add position information to each token's embedding:

```
Final embedding = Token Embedding + Positional Embedding
```

Each position (0, 1, 2, ...) gets a unique vector that's added to the token's embedding.

### Types of Positional Embeddings

#### 1. Learned Positional Embeddings (GPT-2 uses this)

```python
# Simple: just learn a separate embedding for each position
pos_embedding = nn.Embedding(max_seq_len, d_model)

# Position indices: 0, 1, 2, ..., seq_len-1
positions = torch.arange(seq_len)  # [0, 1, 2, ..., 1023]
pos_vectors = pos_embedding(positions)  # [seq_len, d_model]

# Add to token embeddings
final = token_embedding + pos_embedding  # [batch, seq, d_model]
```

**Pros**: Flexible, can learn any position pattern
**Cons**: Limited to max_seq_len positions, no relative position concept

#### 2. Sinusoidal Positional Embeddings (Original Transformer)

```python
import math

def create_sinusoidal_embeddings(seq_len, d_model):
    """
    Fixed (not learned) position encodings using sine/cosine.
    Each dimension uses a different frequency.
    """
    position = torch.arange(seq_len).unsqueeze(1).float()  # [seq_len, 1]
    div_term = torch.exp(
        torch.arange(0, d_model, 2).float() * 
        (-math.log(10000.0) / d_model)
    )
    
    pe = torch.zeros(seq_len, d_model)
    pe[:, 0::2] = torch.sin(position * div_term)   # even indices: sin
    pe[:, 1::2] = torch.cos(position * div_term)   # odd indices: cos
    
    return pe  # [seq_len, d_model]
```

**Why sinusoidal?**
- Unique encoding for each position (different frequencies)
- Can extrapolate to longer sequences than training
- The model can learn to attend by relative position

**Pros**: Can handle longer sequences, no extra parameters
**Cons**: Less flexible than learned

#### 3. Rotary Positional Embeddings (RoPE) — Modern

Used in LLaMA, Mistral, and modern models.

Instead of adding position info, **rotate** the query/key vectors by position-dependent angles.

```python
# Concept: rotate Q and K vectors by angle proportional to position
# This naturally encodes relative positions in attention scores
```

**Pros**: Better for long sequences, naturally handles relative positions
**Cons**: More complex, requires modifications to attention

### Comparison Table

| Method | Type | Used By | Relative Position |
|--------|------|---------|-------------------|
| Learned | Trainable | GPT-2, BERT | No explicit concept |
| Sinusoidal | Fixed | Original Transformer | Via dot product patterns |
| RoPE | Fixed rotation | LLaMA, Mistral | Built into attention |
| ALiBi | Linear bias | MPT, BLOOM | Yes, penalty by distance |

### Why Position Matters: A Concrete Example

```python
tokens = ["The", "cat", "sat", "on", "the", "mat"]

# Without position:
# Each token's representation depends only on its identity
# "cat" looks the same whether it's position 1 or position 4

# With position embedding:
# "cat" at position 1 has a different vector than "cat" at position 4
# The model can distinguish "The cat sat..." from "The dog and cat..."
```

### PyTorch Implementation (GPT-2 Style)

```python
import torch
import torch.nn as nn

class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, max_seq_len, d_model, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, token_ids):
        # token_ids: [batch_size, seq_len]
        batch_size, seq_len = token_ids.shape
        
        # Token embeddings
        tok_emb = self.token_embedding(token_ids)  # [B, T, d_model]
        
        # Position embeddings (0, 1, 2, ..., T-1)
        positions = torch.arange(seq_len, device=token_ids.device)
        pos_emb = self.position_embedding(positions)  # [T, d_model]
        
        # Add together — broadcasting handles batch dimension
        x = tok_emb + pos_emb  # [B, T, d_model]
        
        return self.dropout(x)
```

### Important Takeaways
- Transformers have NO built-in sense of order — they need position info injected
- Positional embeddings are added to token embeddings
- GPT-2 uses learned positional embeddings (trainable vectors per position)
- Sinusoidal encodings are fixed and can extrapolate to longer sequences
- Modern models use RoPE or ALiBi for better long-sequence handling
- Without positional embeddings, "dog bites man" = "man bites dog"
- The choice of positional encoding affects long-sequence capabilities

---

## Video 12: The Entire Data Preprocessing Pipeline

### Overview
This video brings together all preprocessing steps into a single, cohesive pipeline: from raw text to batched tensors ready for model training.

### The Complete Pipeline

```
Raw Text → Load → Tokenize → Create Pairs → Batch → Ready for Training
   ↑         ↑        ↑           ↑          ↑
  .txt    Python   tiktoken   Dataset    DataLoader
 files    I/O      (BPE)      (sliding   (batching,
                               window)    shuffling)
```

### Step-by-Step Implementation

#### Step 1: Load Raw Text

```python
def load_text_file(filepath: str) -> str:
    """Load text from a file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

# Example: Load a book
raw_text = load_text_file("data/the_verdict.txt")
print(f"Loaded {len(raw_text):,} characters")
```

#### Step 2: Split into Train/Validation Sets

```python
def split_data(token_ids: list, train_ratio: float = 0.9):
    """Split tokenized data into train and validation sets."""
    split_idx = int(len(token_ids) * train_ratio)
    return token_ids[:split_idx], token_ids[split_idx:]

train_ids, val_ids = split_data(token_ids)
print(f"Train: {len(train_ids):,} tokens")
print(f"Val:   {len(val_ids):,} tokens")
```

#### Step 3: Create PyTorch Dataset

```python
class GPTDataset(Dataset):
    """Creates sliding windows for next-token prediction."""
    
    def __init__(self, token_ids, block_size):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size
    
    def __len__(self):
        return len(self.data) - self.block_size - 1
    
    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]  # Input
        y = chunk[1:]   # Target (shifted by 1)
        return x, y
```

#### Step 4: Create DataLoader

```python
def create_dataloader(token_ids, block_size, batch_size, shuffle=True):
    """Create a DataLoader from tokenized data."""
    dataset = GPTDataset(token_ids, block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,       # Set >0 for parallel loading
        drop_last=True,      # Avoid partial batches
    )
```

#### Step 5: The Complete Pipeline Function

```python
def create_dataloaders(
    text: str,
    tokenizer,
    block_size: int = 1024,
    batch_size: int = 12,
    train_ratio: float = 0.9,
) -> Tuple[DataLoader, DataLoader]:
    """
    Complete preprocessing pipeline.
    
    Args:
        text: Raw text string
        tokenizer: Tokenizer with encode/decode methods
        block_size: Sequence length for training
        batch_size: Samples per batch
        train_ratio: Fraction of data for training
    
    Returns:
        train_loader, val_loader
    """
    # 1. Tokenize
    token_ids = tokenizer.encode(text)
    print(f"Tokenized: {len(token_ids):,} tokens")
    
    # 2. Split
    split = int(len(token_ids) * train_ratio)
    train_ids = token_ids[:split]
    val_ids = token_ids[split:]
    
    # 3. Create datasets
    train_dataset = GPTDataset(train_ids, block_size)
    val_dataset = GPTDataset(val_ids, block_size)
    
    # 4. Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=True
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    
    return train_loader, val_loader
```

### Handling Multiple Text Files

```python
import glob

def load_multiple_files(pattern: str) -> str:
    """Load and combine multiple text files."""
    texts = []
    for filepath in glob.glob(pattern):
        with open(filepath, 'r', encoding='utf-8') as f:
            texts.append(f.read())
    # Join with separator token
    separator = "<|endoftext|>"
    return separator.join(texts)

# Load all books in a directory
text = load_multiple_files("data/books/*.txt")
```

### Inspecting Your Data

Always verify your preprocessing:

```python
# Get a batch
inputs, targets = next(iter(train_loader))
print(f"Input shape:  {inputs.shape}")   # [batch_size, block_size]
print(f"Target shape: {targets.shape}")  # [batch_size, block_size]

# Decode to verify
decoded = tokenizer.decode(inputs[0].tolist())
print(f"Sample input:\n{decoded[:200]}")
```

### Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| OOM during training | Batch size too large | Reduce batch_size or block_size |
| Slow data loading | Tokenizing on-the-fly | Pre-tokenize and save |
| Uneven batch sizes | Last batch is smaller | Use drop_last=True |
| Validation too slow | Full validation every epoch | Validate every N steps |
| Text encoding errors | Non-UTF8 characters | Specify encoding='utf-8', errors='ignore' |

### Important Takeaways
- The pipeline is: Load → Tokenize → Split → Dataset → DataLoader
- Always split train/validation BEFORE creating batches
- Pre-tokenize and save to disk for faster iteration
- Verify your pipeline by decoding samples back to text
- batch_size and block_size are your main memory tuning knobs
- Use drop_last=True to avoid crashes from partial batches
- The sliding window approach makes training efficient (block_size signals per sample)

---

*End of Chapter 2 — Next: Chapter 3 covers the Attention Mechanism (Videos 13-18)*
