# Chapter 7: Classification Fine-tuning

---

## Video 33: Introduction to LLM Fine-tuning — Python Coding with Hands-on Example

### Overview
This video introduces fine-tuning — adapting a pre-trained LLM to a specific task. We focus on classification fine-tuning (e.g., spam detection) where we add a classification head on top of the base model.

### Why Fine-tune?

Pre-trained LLMs understand language but aren't specialized for tasks:
- Base GPT-2 generates text but can't classify spam
- Fine-tuning teaches it to solve specific problems
- Much cheaper than training from scratch (hours vs weeks)

### The Fine-tuning Recipe

```
1. Start with pre-trained model (has language understanding)
2. Add a task-specific head (e.g., classification layer)
3. Freeze most layers (optional, for efficiency)
4. Train on labeled task data
5. Evaluate on task-specific metrics
```

### Classification Fine-tuning Architecture

```
Input Text → [Tokenizer] → Token IDs
                              ↓
                    [GPT-2 Base Model]
                              ↓
                    Last Token's Hidden State [768-dim]
                              ↓
                    [Classification Head: Linear(768 → num_classes)]
                              ↓
                          Class Probabilities
```

**Key insight**: We use the last token's representation as a "summary" of the entire text, then classify based on that.

### Freeze vs Full Fine-tuning

| Strategy | What gets updated | Speed | Quality |
|----------|------------------|-------|---------|
| **Full fine-tune** | All parameters | Slow | Best |
| **Freeze backbone** | Only classification head | Fast | Good for simple tasks |
| **Layer-wise LR** | All, but lower layers get smaller LR | Medium | Best practice |

### Important Takeaways
- Fine-tuning adapts pre-trained models to specific tasks
- Classification fine-tuning adds a Linear head on top
- The last token's hidden state represents the entire sequence
- Much more efficient than training from scratch
- Choose freeze strategy based on task complexity and compute budget

---

## Video 34: DataLoaders in LLM Classification Fine-tuning

### Overview
This video implements the data loading pipeline for classification fine-tuning — handling labeled datasets (text + label pairs) and creating appropriate batches.

### The Dataset Format

Classification datasets have (text, label) pairs:
```python
data = [
    ("Win a free iPhone! Click here!", 1),  # spam
    ("Meeting rescheduled to 3pm", 0),       # not spam
    ("Congratulations! You've won $1000", 1), # spam
    ("Can you review this document?", 0),    # not spam
]
```

### Classification Dataset

```python
from torch.utils.data import Dataset

class ClassificationDataset(Dataset):
    """
    Dataset for text classification fine-tuning.
    
    Each sample: (text, label)
    - text: string
    - label: integer class index
    """
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        tokens = self.tokenizer.encode(text)
        
        # Truncate/pad to max_length
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        else:
            tokens = tokens + [0] * (self.max_length - len(tokens))
        
        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }
```

### Padding and Masking

For batched classification, sequences need to be the same length:

```python
def collate_fn(batch):
    """Pad sequences to the same length within a batch."""
    input_ids = [item['input_ids'] for item in batch]
    labels = torch.stack([item['labels'] for item in batch])
    
    # Pad to max length in batch
    max_len = max(len(ids) for ids in input_ids)
    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    
    for i, ids in enumerate(input_ids):
        padded[i, :len(ids)] = ids
    
    return {'input_ids': padded, 'labels': labels}
```

### Important Takeaways
- Classification datasets are (text, label) pairs
- Need to tokenize and pad/truncate to fixed length
- Padding ensures uniform batch sizes
- Use a collate function for dynamic padding per batch

---

## Video 35: Coding the Model Architecture for LLM Classification Fine-tuning

### Overview
This video implements the classification model — taking our GPT-2 base and adding a classification head on top.

### The Classification Model

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GPT2ForClassification(nn.Module):
    """
    GPT-2 with a classification head for fine-tuning.
    
    Uses the last token's hidden state from GPT-2
    and passes it through a linear layer to get class logits.
    
    Args:
        base_model: Pre-trained GPT-2 model
        num_classes: Number of classification classes
        dropout: Dropout rate for classification head
    """
    
    def __init__(self, base_model, num_classes=2, dropout=0.1):
        super().__init__()
        self.base_model = base_model
        
        # Classification head: [d_model] → [num_classes]
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_model.n_embd, num_classes)
        )
    
    def forward(self, input_ids):
        """
        Args:
            input_ids: [batch, seq_len] — token IDs
        
        Returns:
            logits: [batch, num_classes] — class logits
        """
        # Get hidden states from base model
        # Forward through GPT-2 blocks
        B, T = input_ids.shape
        
        tok_emb = self.base_model.token_embedding(input_ids)
        pos_emb = self.base_model.position_embedding(
            torch.arange(T, device=input_ids.device)
        )
        x = tok_emb + pos_emb
        
        for block in self.base_model.blocks:
            x = block(x)
        
        x = self.base_model.ln_final(x)  # [batch, seq, d_model]
        
        # Use last token's hidden state
        last_token_hidden = x[:, -1, :]  # [batch, d_model]
        
        # Classify
        logits = self.classifier(last_token_hidden)  # [batch, num_classes]
        
        return logits
```

### Why the Last Token?

The causal attention mechanism means the last token has attended to ALL previous tokens. Its hidden state contains a "summary" of the entire sequence:

```
Token 0: sees [0]
Token 1: sees [0, 1]
Token 2: sees [0, 1, 2]
...
Token N: sees [0, 1, 2, ..., N] ← has full context!
```

### Freezing the Base Model

For efficient fine-tuning, freeze the pre-trained backbone:

```python
# Freeze all base model parameters
for param in model.base_model.parameters():
    param.requires_grad = False

# Only classification head will be trained
# Trainable params: num_classes × d_model (tiny!)
```

### Layer-wise Learning Rates

Better approach: different learning rates per layer:

```python
# Lower layers: smaller LR (closer to pre-trained)
# Higher layers: larger LR (more adaptation needed)
# Classification head: largest LR

param_groups = [
    {'params': model.base_model.token_embedding.parameters(), 'lr': 1e-5},
    {'params': model.base_model.blocks[:6].parameters(), 'lr': 5e-5},
    {'params': model.base_model.blocks[6:].parameters(), 'lr': 1e-4},
    {'params': model.classifier.parameters(), 'lr': 1e-3},
]

optimizer = AdamW(param_groups)
```

### Important Takeaways
- Classification head is a simple Linear layer: d_model → num_classes
- Uses last token's hidden state as the sequence representation
- Can freeze base model for faster, more stable training
- Layer-wise learning rates give better results than single LR
- The causal structure guarantees the last token sees all context

---

## Video 36: Coding a Fine-tuned LLM Spam Classification Model — From Scratch

### Overview
This video puts everything together — creating a complete spam classification system using our fine-tuned GPT-2 model.

### Complete Training Loop for Classification

```python
def train_classification(model, train_loader, val_loader, 
                         num_epochs=3, lr=1e-4, device='cuda'):
    """Train classification model."""
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward
            logits = model(input_ids)
            loss = F.cross_entropy(logits, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Stats
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        train_acc = correct / total
        
        # Validation
        val_acc = evaluate_classification(model, val_loader, device)
        
        print(f"Epoch {epoch+1}: "
              f"train_loss={total_loss/len(train_loader):.4f}, "
              f"train_acc={train_acc:.4f}, "
              f"val_acc={val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_spam_classifier.pt')
    
    return model


def evaluate_classification(model, dataloader, device='cuda'):
    """Evaluate classification accuracy."""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            logits = model(input_ids)
            preds = logits.argmax(dim=-1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    
    return correct / total
```

### Using the Classifier

```python
def predict_spam(model, tokenizer, text, device='cuda'):
    """Predict whether a text is spam."""
    model.eval()
    
    # Tokenize
    tokens = tokenizer.encode(text)
    input_tensor = torch.tensor([tokens], device=device)
    
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=-1)
        pred = logits.argmax(dim=-1).item()
    
    return {
        'is_spam': bool(pred),
        'confidence': probs[0][pred].item()
    }

# Test
result = predict_spam(model, tokenizer, "Congratulations! You've won $1000!")
print(f"Spam: {result['is_spam']}, Confidence: {result['confidence']:.2%}")
```

### Important Takeaways
- Classification fine-tuning needs far less data than pretraining
- Training for 2-3 epochs is usually sufficient
- Use lower learning rate than pretraining (1e-4 to 1e-5)
- Monitor validation accuracy (not loss) for early stopping
- The classifier can achieve >95% accuracy even with small datasets
- Freezing the base model works well for simple classification tasks

---

*End of Chapter 7 — Next: Chapter 8 covers Instruction Fine-tuning (Videos 37-41)*
