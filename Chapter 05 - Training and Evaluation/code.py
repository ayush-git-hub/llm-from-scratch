"""
Chapter 5: Training and Evaluation
====================================

Complete training loop for GPT-2, including loss computation,
evaluation, checkpointing, and text generation.

Videos covered:
  - Video 25: GPT-2 Next Token Prediction
  - Video 26: LLM Loss Function
  - Video 27: Evaluating on Real Dataset
  - Video 28: Complete Pre-training Loop
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader
import time
import os
from typing import Optional, Dict, List, Tuple
import json


# ============================================================
# Video 25-26: Loss Computation
# ============================================================

class LMHeadLoss(nn.Module):
    """
    Language Modeling loss using cross-entropy.
    
    For each position in the sequence, the model predicts the
    next token. We compute cross-entropy between the predicted
    distribution and the actual next token.
    
    Formula:
        loss = -1/N * sum(log(P(target_token | context)))
    
    Also computes perplexity as a more interpretable metric.
    """
    
    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute cross-entropy loss.
        
        Args:
            logits: [batch, seq_len, vocab_size] — raw model outputs
            targets: [batch, seq_len] — integer token IDs (ground truth)
        
        Returns:
            loss: scalar tensor
        """
        # Flatten for cross_entropy: [batch*seq_len, vocab_size] and [batch*seq_len]
        batch_size, seq_len, vocab_size = logits.shape
        
        loss = F.cross_entropy(
            logits.view(-1, vocab_size),   # [B*T, V]
            targets.view(-1),               # [B*T]
            ignore_index=self.ignore_index,
            reduction='mean'
        )
        
        return loss
    
    @staticmethod
    def perplexity(loss: torch.Tensor) -> torch.Tensor:
        """
        Convert loss to perplexity.
        
        PPL = exp(loss)
        
        Interpretation: the model is as confused as if it had
        to choose uniformly among PPL equally likely tokens.
        """
        return torch.exp(loss)


def compute_token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute what fraction of next tokens the model predicts correctly.
    
    Note: Even well-trained models only get ~40-60% on natural
    text because language is inherently ambiguous.
    """
    predictions = logits.argmax(dim=-1)  # [batch, seq_len]
    correct = (predictions == targets).float().mean()
    return correct.item()


# ============================================================
# Video 27: Evaluation
# ============================================================

class Evaluator:
    """
    Comprehensive evaluation of language model performance.
    
    Computes:
    - Cross-entropy loss
    - Perplexity
    - Token-level accuracy
    - Qualitative samples
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.loss_fn = LMHeadLoss()
    
    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate model on a dataset.
        
        Returns dict with keys: loss, perplexity, accuracy
        """
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        total_correct = 0
        
        for inputs, targets in dataloader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward
            logits = self.model(inputs)
            
            # Loss (sum for averaging)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                reduction='sum'
            )
            
            # Accuracy
            preds = logits.argmax(dim=-1)
            correct = (preds == targets).sum().item()
            
            total_loss += loss.item()
            total_tokens += targets.numel()
            total_correct += correct
        
        avg_loss = total_loss / total_tokens
        metrics = {
            'loss': avg_loss,
            'perplexity': torch.exp(torch.tensor(avg_loss)).item(),
            'accuracy': total_correct / total_tokens,
            'tokens_evaluated': total_tokens,
        }
        
        return metrics
    
    @torch.no_grad()
    def generate_samples(self,
                        tokenizer,
                        prompts: List[str],
                        max_new_tokens: int = 50,
                        temperature: float = 1.0,
                        top_k: Optional[int] = None) -> List[str]:
        """
        Generate text samples for qualitative evaluation.
        """
        self.model.eval()
        samples = []
        
        for prompt in prompts:
            input_ids = tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], device=self.device)
            
            # Generate
            if hasattr(self.model, 'generate'):
                output = self.model.generate(
                    input_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k
                )
            else:
                output = self._simple_generate(
                    input_tensor, max_new_tokens, temperature, top_k
                )
            
            text = tokenizer.decode(output[0].tolist())
            samples.append(text)
        
        return samples
    
    @torch.no_grad()
    def _simple_generate(self, input_ids: torch.Tensor, max_new_tokens: int,
                         temperature: float, top_k: Optional[int]) -> torch.Tensor:
        """Simple greedy/temperature sampling generation."""
        for _ in range(max_new_tokens):
            logits = self.model(input_ids)
            next_logits = logits[0, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[-1]] = float('-inf')
            
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
        
        return input_ids


# ============================================================
# Video 28: Complete Training Loop
# ============================================================

class GPTTrainer:
    """
    Complete training loop for GPT-2 with all best practices.
    
    Features:
      - AdamW optimizer with weight decay separation
      - Gradient clipping for stability
      - Cosine LR scheduling with warmup
      - Periodic evaluation and logging
      - Checkpoint saving (best model)
      - Mixed precision training support
      - Training history tracking
    
    Usage:
        trainer = GPTTrainer(model, train_loader, val_loader)
        history = trainer.train(num_epochs=10)
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 learning_rate: float = 5e-4,
                 weight_decay: float = 0.1,
                 warmup_steps: int = 100,
                 max_epochs: int = 10,
                 grad_clip: float = 1.0,
                 eval_interval: int = 500,
                 device: str = 'cuda',
                 checkpoint_dir: str = 'checkpoints',
                 use_amp: bool = False):
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.grad_clip = grad_clip
        self.eval_interval = eval_interval
        self.use_amp = use_amp and torch.cuda.is_available()
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Automatic Mixed Precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Separate parameters for weight decay
        # No decay for biases and LayerNorm parameters
        decay_params = []
        no_decay_params = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if any(nd in name for nd in ['bias', 'ln', 'norm', 'embed']):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        self.optimizer = AdamW([
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ], lr=learning_rate, betas=(0.9, 0.95))
        
        # Learning rate scheduler with warmup
        total_steps = len(train_loader) * max_epochs
        self.scheduler = self._create_scheduler(warmup_steps, total_steps)
        
        self.step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.history = {
            'train_loss': [], 'val_loss': [], 'val_perplexity': [],
            'val_accuracy': [], 'learning_rate': [], 'step': []
        }
        
        self.loss_fn = LMHeadLoss()
        self.evaluator = Evaluator(model, device)
    
    def _create_scheduler(self, warmup_steps: int, total_steps: int):
        """Create LR scheduler with linear warmup and cosine decay."""
        return torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                LinearLR(self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps),
                CosineAnnealingLR(self.optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6)
            ],
            milestones=[warmup_steps]
        )
    
    def train_epoch(self) -> float:
        """Train for one epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (inputs, targets) in enumerate(self.train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Forward with optional mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(inputs)
                    loss = self.loss_fn(logits, targets)
            else:
                logits = self.model(inputs)
                loss = self.loss_fn(logits, targets)
            
            # Backward
            self.optimizer.zero_grad()
            
            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
            
            self.scheduler.step()
            self.step += 1
            
            total_loss += loss.item()
            num_batches += 1
            
            # Periodic evaluation
            if self.step % self.eval_interval == 0:
                self._log_progress(loss.item())
        
        return total_loss / num_batches
    
    def _log_progress(self, current_train_loss: float):
        """Log training progress with evaluation."""
        metrics = self.evaluator.evaluate(self.val_loader)
        lr = self.optimizer.param_groups[0]['lr']
        
        self.history['step'].append(self.step)
        self.history['train_loss'].append(current_train_loss)
        self.history['val_loss'].append(metrics['loss'])
        self.history['val_perplexity'].append(metrics['perplexity'])
        self.history['val_accuracy'].append(metrics['accuracy'])
        self.history['learning_rate'].append(lr)
        
        print(f"  Step {self.step:>6d}: "
              f"train_loss={current_train_loss:.4f} | "
              f"val_loss={metrics['loss']:.4f} | "
              f"val_ppl={metrics['perplexity']:.2f} | "
              f"val_acc={metrics['accuracy']:.4f} | "
              f"lr={lr:.2e}")
        
        # Save best checkpoint
        if metrics['loss'] < self.best_val_loss:
            self.best_val_loss = metrics['loss']
            self.save_checkpoint(os.path.join(self.checkpoint_dir, 'best.pt'))
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'step': self.step,
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step = checkpoint['step']
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint.get('history', self.history)
        print(f"Loaded checkpoint from step {self.step}")
    
    def train(self, num_epochs: int) -> Dict:
        """
        Run complete training.
        
        Returns:
            history: Dict containing training metrics
        """
        print("=" * 60)
        print("Starting GPT-2 Training")
        print("=" * 60)
        print(f"Epochs: {num_epochs}")
        print(f"Steps per epoch: {len(self.train_loader)}")
        print(f"Total steps: {len(self.train_loader) * num_epochs}")
        print(f"Device: {self.device}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"Grad clip: {self.grad_clip}")
        print("=" * 60)
        
        # Initial evaluation
        metrics = self.evaluator.evaluate(self.val_loader)
        print(f"\nInitial: val_loss={metrics['loss']:.4f}, "
              f"val_ppl={metrics['perplexity']:.2f}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            epoch_time = time.time() - epoch_start
            
            # Evaluate
            val_metrics = self.evaluator.evaluate(self.val_loader)
            
            print(f"\nEpoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s):")
            print(f"  Train loss: {train_loss:.4f}")
            print(f"  Val loss:   {val_metrics['loss']:.4f}")
            print(f"  Val PPL:    {val_metrics['perplexity']:.2f}")
            print(f"  Val acc:    {val_metrics['accuracy']:.4f}")
            
            # Save periodic checkpoint
            self.save_checkpoint(
                os.path.join(self.checkpoint_dir, f'epoch_{epoch+1}.pt')
            )
        
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training complete! ({total_time:.1f}s total)")
        print(f"Best val loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}")
        
        return self.history


# ============================================================
# Utility: Training Visualizer
# ============================================================

class TrainingVisualizer:
    """Visualize training progress (text-based, no matplotlib dependency)."""
    
    @staticmethod
    def plot_history(history: Dict, width: int = 60):
        """Print a text-based plot of training history."""
        if not history['step']:
            print("No training history to plot.")
            return
        
        print("\n" + "=" * 60)
        print("Training History")
        print("=" * 60)
        
        # Plot validation loss
        steps = history['step']
        losses = history['val_loss']
        
        if len(losses) < 2:
            print("Need at least 2 data points to plot.")
            return
        
        min_loss, max_loss = min(losses), max(losses)
        range_loss = max_loss - min_loss if max_loss > min_loss else 1
        
        print(f"\nValidation Loss (min={min_loss:.4f}, max={max_loss:.4f}):")
        print("-" * (width + 15))
        
        for i, (step, loss) in enumerate(zip(steps, losses)):
            bar_len = int((loss - min_loss) / range_loss * width)
            bar = "█" * bar_len + "░" * (width - bar_len)
            marker = " ← best" if loss == min_loss else ""
            print(f"  S{step:>5d} [{bar}] {loss:.4f}{marker}")
        
        # Summary table
        print(f"\n{'Metric':<20} {'Value':>10}")
        print("-" * 35)
        print(f"{'Final val loss':<20} {losses[-1]:>10.4f}")
        print(f"{'Best val loss':<20} {min_loss:>10.4f}")
        print(f"{'Final perplexity':<20} {history['val_perplexity'][-1]:>10.2f}")
        print(f"{'Final accuracy':<20} {history['val_accuracy'][-1]:>10.4f}")


# ============================================================
# Quick Training Script
# ============================================================

def quick_train(model, train_loader, val_loader, num_epochs=3, device='cuda', **kwargs):
    """
    Convenience function for quick training runs.
    
    Usage:
        history = quick_train(model, train_loader, val_loader, num_epochs=5)
    """
    trainer = GPTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        **kwargs
    )
    
    history = trainer.train(num_epochs)
    TrainingVisualizer.plot_history(history)
    
    return trainer, history


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 5: Training and Evaluation")
    print("=" * 60)
    
    # Show loss computation example
    print("\n--- Loss Computation Example ---")
    
    vocab_size = 50257
    batch_size, seq_len = 4, 32
    
    # Dummy logits and targets
    logits = torch.randn(batch_size, seq_len, vocab_size)
    targets = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    loss_fn = LMHeadLoss()
    loss = loss_fn(logits, targets)
    ppl = LMHeadLoss.perplexity(loss)
    acc = compute_token_accuracy(logits, targets)
    
    print(f"Loss:      {loss.item():.4f}")
    print(f"Perplexity: {ppl.item():.2f}")
    print(f"Accuracy:   {acc:.4f}")
    
    # Show perplexity interpretation
    print(f"\nPerplexity interpretation:")
    for l in [1.0, 2.0, 3.0, 4.0, 5.0]:
        print(f"  Loss {l:.1f} → PPL {torch.exp(torch.tensor(l)):.1f}")
    
    print("\n✓ Training and evaluation code ready!")
