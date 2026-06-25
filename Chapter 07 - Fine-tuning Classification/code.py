"""
Chapter 7: Classification Fine-tuning
======================================

Fine-tuning GPT-2 for classification tasks (e.g., spam detection).

Videos covered:
  - Video 33: Introduction to LLM Fine-tuning
  - Video 34: DataLoaders for Classification
  - Video 35: Classification Model Architecture
  - Video 36: Spam Classification from Scratch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from typing import List, Tuple, Optional, Dict
import random


# ============================================================
# Video 34: Classification Dataset
# ============================================================

class TextClassificationDataset(Dataset):
    """
    Dataset for text classification fine-tuning.
    
    Each sample is (text, label) where label is an integer
    class index.
    
    Handles tokenization, truncation, and padding internally.
    """
    
    def __init__(self,
                 texts: List[str],
                 labels: List[int],
                 tokenizer,
                 max_length: int = 512):
        assert len(texts) == len(labels), "Texts and labels must match"
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> dict:
        """Get a single sample with padding to max_length."""
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize and truncate
        tokens = self.tokenizer.encode(text)[:self.max_length]
        
        # Pad to max_length
        padding = [0] * (self.max_length - len(tokens))
        tokens = tokens + padding
        
        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long),
            'length': len(self.tokenizer.encode(text))  # Original length
        }


def create_classification_loaders(
    texts: List[str],
    labels: List[int],
    tokenizer,
    max_length: int = 512,
    batch_size: int = 8,
    train_ratio: float = 0.8,
    shuffle: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """Create train/validation DataLoaders for classification."""
    
    # Shuffle and split
    data = list(zip(texts, labels))
    if shuffle:
        random.shuffle(data)
    
    split = int(len(data) * train_ratio)
    train_data = data[:split]
    val_data = data[split:]
    
    train_texts, train_labels = zip(*train_data)
    val_texts, val_labels = zip(*val_data)
    
    # Create datasets
    train_dataset = TextClassificationDataset(
        list(train_texts), list(train_labels), tokenizer, max_length
    )
    val_dataset = TextClassificationDataset(
        list(val_texts), list(val_labels), tokenizer, max_length
    )
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader


# ============================================================
# Video 35: Classification Model Architecture
# ============================================================

class GPT2Classifier(nn.Module):
    """
    GPT-2 with a classification head for fine-tuning.
    
    Architecture:
        1. Pass input through GPT-2 base model
        2. Extract last token's hidden state
        3. Pass through classification head
        4. Output class logits
    
    The last token is used because causal attention ensures
    it has "seen" all previous tokens — it acts as a summary.
    
    Args:
        base_model: GPT-2 model (from Chapter 4)
        num_classes: Number of output classes
        dropout: Dropout on classification head
    """
    
    def __init__(self, base_model: nn.Module, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        
        # Classification head: d_model → num_classes
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(base_model.n_embd, num_classes, bias=True)
        )
        
        # Initialize classifier weights
        self._init_classifier()
    
    def _init_classifier(self):
        """Initialize classifier with small random weights."""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for classification.
        
        Args:
            input_ids: [batch, seq_len] — token IDs
        
        Returns:
            logits: [batch, num_classes] — class logits
        """
        B, T = input_ids.shape
        
        # Embeddings
        tok_emb = self.base_model.token_embedding(input_ids)
        pos_emb = self.base_model.position_embedding(
            torch.arange(T, device=input_ids.device)
        )
        x = tok_emb + pos_emb
        
        # Transformer blocks
        for block in self.base_model.blocks:
            x = block(x)
        
        # Final layer norm
        x = self.base_model.ln_final(x)  # [batch, seq_len, d_model]
        
        # Extract last token's hidden state (the "summary" token)
        # Causal attention means last token has seen all previous tokens
        last_hidden = x[:, -1, :]  # [batch, d_model]
        
        # Classify
        logits = self.classifier(last_hidden)  # [batch, num_classes]
        
        return logits
    
    def freeze_base(self):
        """Freeze base model — only train classification head."""
        for param in self.base_model.parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Base frozen. Trainable params: {trainable:,}")
    
    def unfreeze_base(self):
        """Unfreeze base model for full fine-tuning."""
        for param in self.base_model.parameters():
            param.requires_grad = True
    
    def get_layerwise_lr_groups(self, head_lr: float = 1e-3,
                                 base_lr: float = 1e-5):
        """
        Get parameter groups with different learning rates per layer.
        Lower layers get smaller LR (closer to pre-trained).
        """
        groups = [
            {'params': self.classifier.parameters(), 'lr': head_lr},
        ]
        
        # Base model layers get progressively smaller LR
        n_blocks = len(self.base_model.blocks)
        for i, block in enumerate(self.base_model.blocks):
            # Linear interpolation: deeper layers get slightly higher LR
            lr = base_lr * (0.5 + 0.5 * (i / max(n_blocks - 1, 1)))
            groups.append({
                'params': block.parameters(),
                'lr': lr,
                'weight_decay': 0.01
            })
        
        # Embeddings get smallest LR
        groups.append({
            'params': list(self.base_model.token_embedding.parameters()) +
                     list(self.base_model.position_embedding.parameters()),
            'lr': base_lr * 0.5,
            'weight_decay': 0.0
        })
        
        return groups


# ============================================================
# Video 36: Complete Classification Training
# ============================================================

class ClassificationTrainer:
    """
    Complete trainer for classification fine-tuning.
    """
    
    def __init__(self,
                 model: GPT2Classifier,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 0.01,
                 device: str = 'cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.history = {'train_loss': [], 'train_acc': [], 
                       'val_loss': [], 'val_acc': []}
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train one epoch. Returns (avg_loss, accuracy)."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward
            logits = self.model(input_ids)
            loss = F.cross_entropy(logits, labels)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Stats
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        return total_loss / len(self.train_loader), correct / total
    
    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float]:
        """Evaluate on validation set. Returns (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            logits = self.model(input_ids)
            loss = F.cross_entropy(logits, labels)
            
            total_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        
        return total_loss / len(self.val_loader), correct / total
    
    def train(self, num_epochs: int) -> dict:
        """Complete training loop."""
        print("=" * 60)
        print(f"Classification Fine-tuning: {num_epochs} epochs")
        print("=" * 60)
        
        best_val_acc = 0.0
        
        for epoch in range(num_epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.evaluate()
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                print(f"  ★ New best validation accuracy: {best_val_acc:.4f}")
        
        print(f"\nBest validation accuracy: {best_val_acc:.4f}")
        return self.history


# ============================================================
# Spam Classification Example
# ============================================================

def get_spam_dataset() -> Tuple[List[str], List[int]]:
    """
    Create a small spam classification dataset for demonstration.
    
    Returns:
        texts: List of text strings
        labels: List of labels (0=ham, 1=spam)
    """
    data = [
        # Ham (label=0)
        ("Can we reschedule our meeting to 3pm?", 0),
        ("Please review the attached document and send feedback.", 0),
        ("Thanks for your help with the project last week.", 0),
        ("The package has been delivered to your address.", 0),
        ("Happy birthday! Hope you have a great day.", 0),
        ("Your appointment is confirmed for tomorrow at 10am.", 0),
        ("Let me know when you're free to chat about the proposal.", 0),
        ("The report is ready for your review.", 0),
        ("See you at the conference next week!", 0),
        ("Your order #12345 has been shipped.", 0),
        ("Can you send me the latest version of the file?", 0),
        ("The team meeting is moved to Thursday.", 0),
        ("Great work on the presentation today!", 0),
        ("Your password reset link is ready.", 0),
        ("Invoice #987 for your recent purchase.", 0),
        
        # Spam (label=1)
        ("Congratulations! You've won a free iPhone! Click here now!", 1),
        ("URGENT: Your account will be suspended. Verify now!", 1),
        ("You won $1,000,000! Claim your prize immediately!!!", 1),
        ("Buy cheap viagra pills now!!! 80% discount!!!", 1),
        ("You're a winner! Call this number to claim your reward!", 1),
        ("Act now! Limited time offer! Free money!", 1),
        ("Your PayPal account has been compromised. Click here.", 1),
        ("Earn $5000/week from home! No experience needed!", 1),
        ("Hot singles in your area want to meet you!", 1),
        ("You've been selected for a cash reward! Claim now!", 1),
        ("Free gift! You've won a luxury vacation!", 1),
        ("URGENT: Lottery winner! Contact us immediately!", 1),
        ("Make money fast! Guaranteed returns!", 1),
        ("Your bank account needs verification. Click here.", 1),
        ("Exclusive deal! 90% off all products!", 1),
    ]
    
    texts, labels = zip(*data)
    return list(texts), list(labels)


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 7: Classification Fine-tuning")
    print("=" * 60)
    
    # Show dataset info
    texts, labels = get_spam_dataset()
    print(f"\nDataset: {len(texts)} samples")
    print(f"  Ham:  {sum(1 for l in labels if l == 0)}")
    print(f"  Spam: {sum(1 for l in labels if l == 1)}")
    
    # Show architecture info
    print(f"\nModel architecture:")
    print(f"  Base: GPT-2 (frozen)")
    print(f"  Head: Linear(768 → 2)")
    print(f"  Total head params: 768 × 2 + 2 = 1,538")
    
    print("\n✓ Classification fine-tuning code ready!")
