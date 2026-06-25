# Chapter 5: Training and Evaluation

---

## Video 25: Coding GPT-2 to Predict the Next Token

### Overview
This video demonstrates how to use our GPT-2 model for next-token prediction — the core task that LLMs are trained on. We implement the forward pass and show how the model generates token probabilities.

### How Next-Token Prediction Works

At its core, an LLM is trained to answer: "Given the previous tokens, what comes next?"

```
Context: "The cat sat on the"
Target:  "mat"

Model's job: Assign high probability to "mat" and low probability to everything else
```

### The Forward Pass

```python
# 1. Tokenize input
input_ids = tokenizer.encode("The cat sat on the")  # [8, 6, 3, 5, 1]
input_tensor = torch.tensor([input_ids])             # [1, 5]

# 2. Forward pass through model
logits = model(input_tensor)  # [1, 5, 50257]

# 3. Extract logits for the last position (what comes next)
next_token_logits = logits[0, -1, :]  # [50257]

# 4. Convert to probabilities
probs = F.softmax(next_token_logits, dim=-1)  # [50257]

# 5. Top predictions
top_probs, top_indices = torch.topk(probs, 5)
for prob, idx in zip(top_probs, top_indices):
    token = tokenizer.decode([idx.item()])
    print(f"{token!r}: {prob:.4f}")
# Output might look like:
# ' mat': 0.3124
# ' floor': 0.0891
# ' table': 0.0672
# ' chair': 0.0433
# ' bed': 0.0298
```

### Understanding the Output

The model outputs **logits** (raw scores) for each token in the vocabulary:

```
Logits shape: [batch_size, seq_len, vocab_size]
               [1,        5,       50257]

For each position in the sequence, we get a score for every possible token.
Higher score = model thinks this token is more likely.
```

During training, we compare these logits against the actual next token.

### The Probability Distribution

After softmax, logits become a probability distribution:

```
Properties:
1. All values between 0 and 1
2. Sum to 1.0
3. Higher probability = model more confident

Example distribution for next token after "The cat sat on the":
" mat"     → 31.2% (most likely)
" floor"   → 8.9%
" table"   → 6.7%
" chair"   → 4.3%
" bed"     → 3.0%
... (49,252 other tokens split the remaining 45.9%)
```

### Generating Text: The Autoregressive Process

```python
def generate_simple(model, prompt, max_tokens=20):
    """Generate text one token at a time."""
    tokens = tokenizer.encode(prompt)
    
    for _ in range(max_tokens):
        # Forward pass
        input_tensor = torch.tensor([tokens[-1024:]])  # keep last 1024
        logits = model(input_tensor)
        
        # Get prediction for last position
        next_logits = logits[0, -1, :]
        probs = F.softmax(next_logits, dim=-1)
        
        # Greedy: pick most likely token
        next_token = torch.argmax(probs).item()
        
        # Append and continue
        tokens.append(next_token)
    
    return tokenizer.decode(tokens)
```

**The loop**: predict → append → predict again with the longer context.

### Important Takeaways
- The model outputs logits for every token at every position
- Softmax converts logits to a probability distribution
- Next-token prediction: look at logits for the last position
- Generation is autoregressive: predict one token, append, repeat
- The probability distribution shows what the model "believes" comes next

---

## Video 26: Measuring the LLM Loss Function

### Overview
This video implements the loss function for training LLMs — cross-entropy loss. Understanding the loss is crucial for debugging training and evaluating model quality.

### What is Cross-Entropy Loss?

Cross-entropy measures the difference between two probability distributions:
- **Predicted**: The model's output (softmax of logits)
- **Target**: The one-hot encoded true next token

```
CE(predicted, target) = -log(predicted_probability_of_correct_token)
```

**Intuition**: How "surprised" is the model by the correct answer?
- If model assigns 100% to correct token → loss = 0 (not surprised)
- If model assigns 1% to correct token → loss = 4.6 (very surprised)
- If model assigns 0.01% → loss = 9.2 (extremely surprised)

### Mathematical Formulation

For a single prediction:
```
L = -log( softmax(logits)[target_token] )
```

For a batch:
```
L = -1/N * Σ_i log( softmax(logits_i)[target_i] )
```

### Implementing the Loss

```python
import torch.nn.functional as F

def compute_loss(logits, targets):
    """
    Compute cross-entropy loss for next-token prediction.
    
    Args:
        logits: [batch, seq_len, vocab_size] — model output
        targets: [batch, seq_len] — true next-token IDs
    
    Returns:
        loss: scalar tensor
    """
    # PyTorch's cross_entropy expects [batch*vocab, vocab_size] and [batch]
    # We need to flatten the batch and sequence dimensions
    batch_size, seq_len, vocab_size = logits.shape
    
    # Reshape: [batch*seq_len, vocab_size]
    logits_flat = logits.view(-1, vocab_size)
    
    # Reshape: [batch*seq_len]
    targets_flat = targets.view(-1)
    
    # Compute loss
    loss = F.cross_entropy(logits_flat, targets_flat)
    
    return loss
```

### Why Cross-Entropy for LLMs?

1. **Naturally handles probability distributions**: Designed for classification
2. **Differentiable**: Can backpropagate gradients
3. **Penalizes confident wrong answers heavily**: -log(p) explodes as p → 0
4. **Standard in NLP**: Used universally for language modeling

### Perplexity: Interpreting the Loss

**Perplexity (PPL)** converts loss into a more intuitive metric:

```
PPL = exp(loss)
```

**Interpretation**: "The model is as confused as if it had to choose uniformly among PPL tokens."

| Perplexity | Meaning |
|-----------|---------|
| 100 | Model unsure among ~100 equally likely tokens |
| 50 | Model narrows down to ~50 likely tokens |
| 20 | Model is fairly confident |
| 5 | Model is very confident (close to deterministic) |

```python
def perplexity(loss):
    """Convert cross-entropy loss to perplexity."""
    return torch.exp(loss)

# During training:
# loss ≈ 3.0 → PPL ≈ 20 (decent for early training)
# loss ≈ 2.5 → PPL ≈ 12 (good)
# loss ≈ 2.0 → PPL ≈ 7.4 (very good)
```

### Loss During Training

A typical training curve:
```
Epoch 1:  loss = 4.5 (PPL ≈ 90)   — random guessing
Epoch 2:  loss = 3.2 (PPL ≈ 25)   — learning basic patterns
Epoch 3:  loss = 2.8 (PPL ≈ 16)   — improving
Epoch 5:  loss = 2.4 (PPL ≈ 11)   — decent
Epoch 10: loss = 2.0 (PPL ≈ 7.4)  — good for small model
```

### Important Takeaways
- Cross-entropy loss = -log(probability assigned to correct token)
- Lower loss = model is less "surprised" by the correct answer
- Perplexity = exp(loss) — interpretable as "effective vocabulary size"
- The loss function naturally penalizes confident wrong predictions
- PyTorch's F.cross_entropy handles log-softmax internally (numerically stable)

---

## Video 27: Evaluating LLM Performance on Real Dataset

### Overview
This video implements a complete evaluation framework for measuring LLM performance on a real text dataset. We cover train/validation splits, metrics, and qualitative assessment.

### Evaluation Metrics for LLMs

#### 1. Cross-Entropy Loss (Primary)
```python
val_loss = evaluate(model, val_dataloader)
```
- Lower is better
- Standard metric for optimization
- Can be misleading if overfitting

#### 2. Perplexity
```python
ppl = torch.exp(val_loss)
```
- More interpretable than raw loss
- "Effective branching factor" at each step

#### 3. Token-Level Accuracy
```python
def token_accuracy(logits, targets):
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets).float().mean()
    return correct.item()
```
- What % of next tokens does the model predict correctly?
- Even good models only get ~40-60% (language is ambiguous!)

### Evaluation Function

```python
@torch.no_grad()
def evaluate(model, dataloader, device='cuda'):
    """
    Evaluate model on a dataset.
    
    Returns average loss and perplexity.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        # Forward pass
        logits = model(inputs)
        
        # Compute loss
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            reduction='sum'  # Sum to compute average later
        )
        
        total_loss += loss.item()
        total_tokens += targets.numel()
    
    avg_loss = total_loss / total_tokens
    avg_perplexity = torch.exp(torch.tensor(avg_loss))
    
    return avg_loss, avg_perplexity
```

### Qualitative Evaluation: Generating Samples

Numbers don't tell the full story — always look at generated text:

```python
def generate_samples(model, tokenizer, prompts, max_tokens=50, device='cuda'):
    """Generate and print samples for qualitative evaluation."""
    model.eval()
    
    for prompt in prompts:
        input_ids = tokenizer.encode(prompt)
        input_tensor = torch.tensor([input_ids], device=device)
        
        with torch.no_grad():
            output = model.generate(input_tensor, max_new_tokens=max_tokens)
        
        generated_text = tokenizer.decode(output[0].tolist())
        print(f"Prompt:  {prompt}")
        print(f"Output:  {generated_text}")
        print("-" * 50)
```

### Evaluation Best Practices

1. **Always evaluate on held-out data**: Never test on training data
2. **Use multiple metrics**: Loss + perplexity + accuracy + qualitative
3. **Generate samples regularly**: Numbers can hide problems
4. **Compare to baselines**: Random model (PPL ≈ vocab_size) vs trained
5. **Track over time**: Plot loss curves to spot issues

### Interpreting Results

| Loss | Perplexity | Quality |
|------|-----------|---------|
| > 7.0 | > 1000 | Not learning (check code) |
| 5.0-7.0 | 150-1000 | Very poor |
| 4.0-5.0 | 55-150 | Poor but improving |
| 3.0-4.0 | 20-55 | Decent (basic patterns) |
| 2.0-3.0 | 7-20 | Good (coherent text) |
| 1.5-2.0 | 4.5-7 | Very good |
| < 1.5 | < 4.5 | Excellent (may be overfitting) |

### Important Takeaways
- Evaluation requires held-out validation data (never evaluate on training set)
- Primary metrics: cross-entropy loss and perplexity
- Token accuracy is intuitive but even good models score modestly (~50%)
- Always do qualitative evaluation — read generated samples
- Track metrics over time with plots to diagnose issues
- Compare against baselines to verify the model is actually learning

---

## Video 28: Coding the Entire LLM Pre-training Loop

### Overview
This video implements the complete training loop — putting together the model, data, loss function, optimizer, and training logic. This is the code that actually trains the LLM.

### The Training Loop Structure

```python
for epoch in range(num_epochs):
    for batch in train_dataloader:
        # 1. Forward pass
        logits = model(inputs)
        
        # 2. Compute loss
        loss = cross_entropy(logits, targets)
        
        # 3. Backward pass
        loss.backward()
        
        # 4. Update weights
        optimizer.step()
        optimizer.zero_grad()
```

### Complete Training Implementation

```python
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import time

class GPTTrainer:
    """
    Complete training loop for GPT-2.
    
    Features:
    - AdamW optimizer with weight decay
    - Gradient clipping for stability
    - Learning rate scheduling
    - Periodic evaluation and sample generation
    - Checkpoint saving
    """
    
    def __init__(self, model, train_loader, val_loader,
                 learning_rate=5e-4, weight_decay=0.1,
                 max_epochs=10, grad_clip=1.0,
                 eval_interval=500, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.grad_clip = grad_clip
        self.eval_interval = eval_interval
        
        # Optimizer: AdamW (Adam with decoupled weight decay)
        # Separately configure weight decay (no decay for biases and LayerNorm)
        decay_params = []
        no_decay_params = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if any(nd in name for nd in ['bias', 'ln', 'norm']):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        self.optimizer = AdamW([
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ], lr=learning_rate)
        
        # Learning rate scheduler
        total_steps = len(train_loader) * max_epochs
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=total_steps)
        
        self.step = 0
        self.best_val_loss = float('inf')
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward
            logits = self.model(inputs)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.grad_clip
            )
            
            # Update
            self.optimizer.step()
            self.scheduler.step()
            
            total_loss += loss.item()
            num_batches += 1
            self.step += 1
            
            # Periodic evaluation
            if self.step % self.eval_interval == 0:
                val_loss, val_ppl = self.evaluate()
                print(f"Step {self.step}: "
                      f"train_loss={loss.item():.4f}, "
                      f"val_loss={val_loss:.4f}, "
                      f"val_ppl={val_ppl:.2f}")
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on validation set."""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        for inputs, targets in self.val_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            logits = self.model(inputs)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += targets.numel()
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss))
        
        return avg_loss, perplexity
    
    def save_checkpoint(self, path, val_loss):
        """Save model checkpoint if validation loss improved."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save({
                'step': self.step,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'val_loss': val_loss,
            }, path)
            print(f"Saved checkpoint to {path}")
    
    def train(self, num_epochs, checkpoint_path='checkpoint.pt'):
        """Run full training."""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Steps per epoch: {len(self.train_loader)}")
        print(f"Total steps: {len(self.train_loader) * num_epochs}")
        
        for epoch in range(num_epochs):
            start_time = time.time()
            train_loss = self.train_epoch()
            epoch_time = time.time() - start_time
            
            # End-of-epoch evaluation
            val_loss, val_ppl = self.evaluate()
            
            print(f"\nEpoch {epoch+1}/{num_epochs}:")
            print(f"  Train loss: {train_loss:.4f}")
            print(f"  Val loss:   {val_loss:.4f}")
            print(f"  Val PPL:    {val_ppl:.2f}")
            print(f"  Time:       {epoch_time:.1f}s")
            
            # Save checkpoint
            self.save_checkpoint(checkpoint_path, val_loss)
```

### Key Training Components

#### 1. AdamW Optimizer

AdamW decouples weight decay from gradient updates (better than Adam):

```python
optimizer = AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
```

Parameters:
- **learning_rate**: Step size for updates (5e-4 typical for GPT-2)
- **weight_decay**: L2 regularization (0.1 prevents overfitting)

#### 2. Gradient Clipping

Prevents gradients from becoming too large:

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Without clipping, occasional large gradients can destabilize training.

#### 3. Learning Rate Scheduling

Cosine annealing gradually reduces LR:

```python
scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
```

Benefits:
- Large LR early: fast progress
- Small LR late: fine-tuning, better convergence
- Smooth transition prevents sudden jumps

#### 4. Mixed Precision Training (Optional Speedup)

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    logits = model(inputs)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

Uses float16 for computation (2× speed, half memory) with float32 for stability.

### Training Monitoring

Track these during training:
1. **Training loss**: Should decrease steadily
2. **Validation loss**: Should decrease (watch for overfitting)
3. **Learning rate**: Following schedule
4. **Gradient norm**: Should be stable (not exploding)
5. **Generated samples**: Quality should improve

### Common Training Issues

| Issue | Symptom | Solution |
|-------|---------|----------|
| Loss not decreasing | Flat curve | Check data, learning rate, model code |
| Loss = NaN | Numerical instability | Reduce LR, enable gradient clipping |
| Training loss ↓ but val loss ↑ | Overfitting | Add regularization, reduce model size |
| Very slow training | High time per step | Use GPU, mixed precision, larger batch |
| OOM error | CUDA out of memory | Reduce batch size, use gradient accumulation |

### Important Takeaways
- The training loop: forward → loss → backward → clip → step → schedule
- AdamW with weight decay is the standard optimizer for LLMs
- Gradient clipping (max_norm=1.0) prevents instability
- Cosine learning rate scheduling improves convergence
- Evaluate regularly on validation data to detect overfitting
- Save checkpoints when validation loss improves
- Mixed precision (float16) gives ~2× speedup on modern GPUs
- Monitor both metrics AND generated samples for full picture

---

*End of Chapter 5 — Next: Chapter 6 covers Inference and Model Management (Videos 29-32)*
