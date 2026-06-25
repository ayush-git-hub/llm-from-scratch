"""
Chapter 8: Instruction Fine-tuning
====================================

Fine-tuning GPT-2 to follow instructions using the Alpaca format.

Videos covered:
  - Video 37: Introduction to Instruction Fine-tuning
  - Video 38: Data Batching
  - Video 39: DataLoaders
  - Video 40: Loading Pre-trained Weights
  - Video 41: Training Loop
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from typing import List, Dict, Optional, Tuple
import json


# ============================================================
# Video 37: Alpaca Format and Prompt Construction
# ============================================================

def format_alpaca_prompt(instruction: str, 
                         input_text: str = "", 
                         output: Optional[str] = None) -> str:
    """
    Format a single entry into the Alpaca instruction format.
    
    Template:
        Below is an instruction that describes a task...
        
        ### Instruction:
        {instruction}
        
        ### Input:
        {input_text}  (optional)
        
        ### Response:
        {output}  (optional, for training)
    
    Args:
        instruction: The task description
        input_text: Optional additional context
        output: Optional expected response (for training data)
    
    Returns:
        Formatted prompt string
    """
    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        f"### Instruction:\n{instruction}\n\n"
    )
    
    if input_text:
        prompt += f"### Input:\n{input_text}\n\n"
    
    prompt += "### Response:\n"
    
    if output:
        prompt += output
    
    return prompt


def parse_alpaca_prompt(full_text: str) -> Tuple[str, str, str]:
    """
    Parse a formatted Alpaca prompt back into components.
    
    Returns:
        (instruction, input, output)
    """
    lines = full_text.split('\n')
    instruction = ""
    input_text = ""
    output = ""
    
    section = None
    for line in lines:
        if line.startswith("### Instruction:"):
            section = 'instruction'
        elif line.startswith("### Input:"):
            section = 'input'
        elif line.startswith("### Response:"):
            section = 'output'
            output = line.replace("### Response:", "").strip()
        elif section == 'instruction' and line.strip():
            instruction = line.strip()
        elif section == 'input' and line.strip():
            input_text = line.strip()
        elif section == 'output' and line.strip():
            output += line.strip()
    
    return instruction, input_text, output


# ============================================================
# Sample Instruction Dataset
# ============================================================

def get_sample_instructions() -> List[Dict[str, str]]:
    """Get a small sample instruction dataset for demonstration."""
    return [
        {
            "instruction": "What is the capital of France?",
            "input": "",
            "output": "The capital of France is Paris."
        },
        {
            "instruction": "Explain the concept of machine learning in simple terms.",
            "input": "",
            "output": "Machine learning is a way for computers to learn patterns from data without being explicitly programmed. It's like teaching a computer by showing it examples rather than giving it step-by-step rules."
        },
        {
            "instruction": "Rewrite the following sentence in past tense.",
            "input": "She walks to the store every day.",
            "output": "She walked to the store every day."
        },
        {
            "instruction": "What are the benefits of regular exercise?",
            "input": "",
            "output": "Regular exercise has numerous benefits including improved cardiovascular health, stronger muscles and bones, better mental health, weight management, reduced risk of chronic diseases, and improved sleep quality."
        },
        {
            "instruction": "Convert the following temperature from Celsius to Fahrenheit.",
            "input": "25°C",
            "output": "25°C is equal to 77°F. (Formula: F = C × 9/5 + 32)"
        },
        {
            "instruction": "Summarize the main idea of the following text.",
            "input": "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the English alphabet.",
            "output": "The text explains that the sentence 'The quick brown fox jumps over the lazy dog' is a pangram containing all letters of the English alphabet."
        },
    ]


# ============================================================
# Video 38-39: Instruction Dataset and DataLoader
# ============================================================

class InstructionDataset(Dataset):
    """
    Dataset for instruction fine-tuning.
    
    Creates input-target pairs where only the response portion
    is used for computing loss. The instruction portion is
    masked with -100 (ignored by CrossEntropyLoss).
    
    This ensures the model learns to generate responses, not
    just repeat instructions.
    """
    
    def __init__(self, 
                 data: List[Dict[str, str]],
                 tokenizer,
                 max_length: int = 512):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        for entry in data:
            # Format full text (instruction + response)
            full_text = format_alpaca_prompt(
                entry['instruction'],
                entry.get('input', ''),
                entry.get('output', '')
            )
            
            # Format instruction-only text (for masking)
            instr_text = format_alpaca_prompt(
                entry['instruction'],
                entry.get('input', ''),
                output=None  # No output
            )
            
            # Tokenize
            full_tokens = tokenizer.encode(full_text)[:max_length]
            instr_tokens = tokenizer.encode(instr_text)
            instr_len = min(len(instr_tokens), max_length)
            
            # Create labels: -100 for instruction, token_id for response
            labels = [-100] * instr_len
            if instr_len < len(full_tokens):
                labels.extend(full_tokens[instr_len:])
            labels = labels[:max_length]
            
            # Create input_ids (same as full_tokens)
            input_ids = full_tokens[:max_length]
            
            self.samples.append({
                'input_ids': input_ids,
                'labels': labels,
            })
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        return {
            'input_ids': torch.tensor(sample['input_ids'], dtype=torch.long),
            'labels': torch.tensor(sample['labels'], dtype=torch.long),
        }


def instruction_collate_fn(batch: List[dict]) -> dict:
    """
    Collate function with padding for instruction batches.
    
    Pads input_ids with 0 and labels with -100.
    """
    # Find max length in batch
    max_len = max(len(item['input_ids']) for item in batch)
    
    batch_size = len(batch)
    input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    
    for i, item in enumerate(batch):
        seq_len = len(item['input_ids'])
        input_ids[i, :seq_len] = item['input_ids']
        labels[i, :seq_len] = item['labels']
    
    return {'input_ids': input_ids, 'labels': labels}


def create_instruction_loaders(
    data: List[Dict[str, str]],
    tokenizer,
    max_length: int = 512,
    batch_size: int = 4,
    train_ratio: float = 0.9
) -> Tuple[DataLoader, DataLoader]:
    """Create train/validation DataLoaders for instruction tuning."""
    
    # Split
    split = int(len(data) * train_ratio)
    train_data = data[:split]
    val_data = data[split:]
    
    # Datasets
    train_dataset = InstructionDataset(train_data, tokenizer, max_length)
    val_dataset = InstructionDataset(val_data, tokenizer, max_length)
    
    # Loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=instruction_collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=instruction_collate_fn
    )
    
    return train_loader, val_loader


# ============================================================
# Video 41: Instruction Fine-tuning Trainer
# ============================================================

class InstructionTrainer:
    """
    Complete trainer for instruction fine-tuning.
    
    Key differences from pretraining:
    - Response-only loss (instruction tokens masked)
    - Lower learning rate (1e-5 to 5e-5)
    - Fewer epochs (1-3, overfits quickly)
    - Evaluates by generating sample responses
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 learning_rate: float = 2e-5,
                 weight_decay: float = 0.01,
                 grad_clip: float = 1.0,
                 device: str = 'cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Use ignore_index=-100 to mask instruction tokens
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.grad_clip = grad_clip
        self.history = {'train_loss': [], 'val_loss': []}
    
    def train_epoch(self) -> float:
        """Train one epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward: [batch, seq_len] → [batch, seq_len, vocab_size]
            logits = self.model(input_ids)
            
            # Compute loss (only on response tokens)
            # Flatten: [batch*seq_len, vocab_size] vs [batch*seq_len]
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate on validation set. Returns average loss."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            logits = self.model(input_ids)
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def generate_sample(self, 
                       instruction: str, 
                       input_text: str = "",
                       max_new_tokens: int = 50,
                       temperature: float = 0.8) -> str:
        """Generate a response for qualitative evaluation."""
        self.model.eval()
        
        # Format prompt
        prompt = format_alpaca_prompt(instruction, input_text, output=None)
        input_ids = self.tokenizer.encode(prompt) if hasattr(self, 'tokenizer') else []
        
        if not input_ids:
            return "[Tokenizer not available]"
        
        input_tensor = torch.tensor([input_ids], device=self.device)
        
        # Generate
        for _ in range(max_new_tokens):
            logits = self.model(input_tensor)
            next_logits = logits[0, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
            
            # Stop at reasonable length
            if input_tensor.size(1) > 512:
                break
        
        # Decode and extract response
        full_text = self.tokenizer.decode(input_tensor[0].tolist())
        if "### Response:\n" in full_text:
            return full_text.split("### Response:\n")[-1].strip()
        return full_text.strip()
    
    def train(self, num_epochs: int) -> dict:
        """
        Run complete instruction fine-tuning.
        
        Args:
            num_epochs: Typically 1-3 for instruction tuning
        
        Returns:
            Training history dict
        """
        print("=" * 60)
        print(f"Instruction Fine-tuning: {num_epochs} epochs")
        print("=" * 60)
        
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_loss = self.evaluate()
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            
            print(f"Epoch {epoch+1}/{num_epochs}: "
                  f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                print(f"  ★ New best validation loss!")
        
        print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
        return self.history


# ============================================================
# Utility: Evaluate with Ollama (Video 42 reference)
# ============================================================

def evaluate_with_prompt(model, tokenizer, test_prompts: List[Dict], device='cuda'):
    """
    Evaluate instruction-tuned model with test prompts.
    
    Returns generated responses for manual inspection.
    """
    model.eval()
    results = []
    
    for test in test_prompts:
        instruction = test['instruction']
        input_text = test.get('input', '')
        
        # Format
        prompt = format_alpaca_prompt(instruction, input_text, output=None)
        input_ids = tokenizer.encode(prompt)
        input_tensor = torch.tensor([input_ids], device=device)
        
        # Generate
        with torch.no_grad():
            for _ in range(100):
                logits = model(input_tensor)
                next_logits = logits[0, -1, :]
                probs = F.softmax(next_logits / 0.8, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
                
                if next_token.item() == tokenizer.eot_token:
                    break
        
        full = tokenizer.decode(input_tensor[0].tolist())
        response = full.split("### Response:\n")[-1].strip() if "### Response:\n" in full else full
        
        results.append({
            'instruction': instruction,
            'expected': test.get('output', ''),
            'generated': response
        })
    
    return results


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Chapter 8: Instruction Fine-tuning")
    print("=" * 60)
    
    # Show prompt formatting
    print("\n--- Alpaca Prompt Format ---")
    
    sample = get_sample_instructions()[0]
    prompt = format_alpaca_prompt(**sample)
    print(prompt)
    
    print("\n--- Dataset Statistics ---")
    data = get_sample_instructions()
    print(f"Total samples: {len(data)}")
    
    avg_instr_len = sum(len(d['instruction']) for d in data) / len(data)
    avg_out_len = sum(len(d['output']) for d in data) / len(data)
    print(f"Avg instruction length: {avg_instr_len:.0f} chars")
    print(f"Avg output length: {avg_out_len:.0f} chars")
    
    # Show masking concept
    print("\n--- Loss Masking Concept ---")
    print("Instruction tokens: label = -100 (ignored)")
    print("Response tokens:    label = token_id (learn)")
    print("Example:")
    print("  Tokens: [The, capital, of, France, is, Paris]")
    print("  Labels: [-100, -100, -100, -100, is, Paris]")
    
    print("\n✓ Instruction fine-tuning code ready!")
