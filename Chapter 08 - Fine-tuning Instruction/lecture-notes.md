# Chapter 8: Instruction Fine-tuning

---

## Video 37: Introduction to LLM Instruction Fine-tuning — Loading Dataset — Alpaca Prompt Format

### Overview
This video introduces instruction fine-tuning — teaching LLMs to follow human instructions. We cover the Alpaca dataset format, which structures data as instruction-input-output triplets.

### What is Instruction Fine-tuning?

Standard pretraining teaches the model to predict the next token, but it doesn't explicitly teach the model to **follow instructions**:

```
Pretraining: "The capital of France is" → "Paris"
Instruction: "What is the capital of France?" → "Paris"
```

Instruction fine-tuning formats prompts as explicit instructions, making the model more useful as an assistant.

### The Alpaca Format

The Alpaca dataset uses a structured prompt format:

```
Below is an instruction that describes a task. Write a response 
that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}  (optional, can be empty)

### Response:
{output}  ← This is what the model learns to generate
```

### Example Entries

```json
[
  {
    "instruction": "What is the capital of France?",
    "input": "",
    "output": "The capital of France is Paris."
  },
  {
    "instruction": "Rewrite the following sentence in past tense.",
    "input": "She walks to the store.",
    "output": "She walked to the store."
  },
  {
    "instruction": "Explain the concept of neural networks.",
    "input": "",
    "output": "Neural networks are computational models inspired by..."
  }
]
```

### Why Instruction Format Matters

The explicit structure teaches the model:
1. **Role recognition**: "I'm being asked to do something"
2. **Task separation**: Instruction vs input vs response
3. **Format compliance**: Follow the ### delimiters
4. **Helpful behavior**: Produce useful outputs

### Loading the Dataset

```python
import json

def load_alpaca_data(path):
    """Load Alpaca-format JSON dataset."""
    with open(path) as f:
        data = json.load(f)
    return data

def format_alpaca_prompt(instruction, input_text, output=None):
    """Format a single entry into the Alpaca prompt."""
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

# Example
entry = {
    "instruction": "What is the capital of France?",
    "input": "",
    "output": "Paris"
}
print(format_alpaca_prompt(**entry))
```

### Important Takeaways
- Instruction fine-tuning teaches LLMs to follow explicit instructions
- The Alpaca format uses ### Instruction/Input/Response structure
- The model learns to generate the "Response" section
- This is what transforms a base model into a helpful assistant
- The format is critical — consistent structure leads to consistent behavior

---

## Video 38: Data Batching in LLM Instruction Fine-tuning — Hands-on Project

### Overview
This video implements batching for instruction fine-tuning — handling variable-length sequences by padding and creating the appropriate input-target pairs for training.

### The Training Format

For instruction fine-tuning, we train on the **response** only:

```
Full prompt:
Below is an instruction...
### Instruction:
What is the capital of France?

### Response:
The capital of France is Paris.  ← We train on this part only!
```

The instruction part uses a loss mask (label = -100, which PyTorch ignores):

```python
# Token IDs:     [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# Labels:        [-100, -100, -100, -100, 6, 7, 8, 9, 10, -100]
#                  ↑ instruction (ignore)    ↑ response (learn)
```

### Instruction Dataset with Loss Masking

```python
class InstructionDataset(Dataset):
    """
    Dataset for instruction fine-tuning with response-only loss.
    
    Only computes loss on the response portion, not the instruction.
    """
    
    def __init__(self, data, tokenizer, max_length=512):
        self.samples = []
        
        for entry in data:
            # Format full prompt
            full_text = format_alpaca_prompt(
                entry['instruction'], 
                entry.get('input', ''), 
                entry['output']
            )
            
            # Format instruction-only (for determining mask)
            instr_text = format_alpaca_prompt(
                entry['instruction'],
                entry.get('input', ''),
                output=None  # No output
            )
            
            # Tokenize
            full_tokens = tokenizer.encode(full_text)
            instr_tokens = tokenizer.encode(instr_text)
            
            # Truncate
            full_tokens = full_tokens[:max_length]
            instr_len = len(instr_tokens)
            
            # Create labels: -100 for instruction, token_id for response
            labels = [-100] * min(instr_len, max_length)
            if len(labels) < len(full_tokens):
                labels.extend(full_tokens[len(labels):])
            labels = labels[:max_length]
            
            # Pad
            input_ids = full_tokens + [0] * (max_length - len(full_tokens))
            labels = labels + [-100] * (max_length - len(labels))
            
            self.samples.append({
                'input_ids': torch.tensor(input_ids),
                'labels': torch.tensor(labels)
            })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]
```

### Important Takeaways
- Only the response portion contributes to training loss
- Use -100 as ignore_index for instruction tokens
- Need to track where the instruction ends and response begins
- This focuses learning on generating appropriate responses

---

## Video 39: DataLoaders in Instruction Fine-tuning

### Overview
This video creates the DataLoader for instruction fine-tuning with proper batching and padding.

### Instruction DataLoader

```python
def collate_fn(batch):
    """Collate with padding to max length in batch."""
    input_ids = [item['input_ids'] for item in batch]
    labels = [item['labels'] for item in batch]
    
    # Find max length in batch
    max_len = max(len(ids) for ids in input_ids)
    
    # Pad
    padded_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    padded_labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    
    for i, (ids, lbls) in enumerate(zip(input_ids, labels)):
        padded_ids[i, :len(ids)] = ids
        padded_labels[i, :len(lbls)] = lbls
    
    return {'input_ids': padded_ids, 'labels': padded_labels}

# Create DataLoader
dataset = InstructionDataset(data, tokenizer)
loader = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
```

### Important Takeaways
- Use collate_fn for dynamic padding per batch
- -100 is PyTorch's default ignore_index for CrossEntropyLoss
- Shuffle training data each epoch
- Larger batch sizes stabilize training but need more memory

---

## Video 40: Instruction Fine-tuning — Loading Pre-trained LLM Weights

### Overview
This video shows how to load pre-trained GPT-2 weights into our model before starting instruction fine-tuning — giving us a strong starting point.

### Loading Pre-trained Weights

```python
from code_ch4 import GPT2
from code_ch6 import load_pretrained_gpt2

# 1. Create fresh model
model = GPT2(vocab_size=50257, n_layer=12, n_head=12, n_embd=768)

# 2. Load OpenAI's pre-trained weights
model = load_pretrained_gpt2(model, 'gpt2')

# 3. Now ready for instruction fine-tuning
# The model understands language; we just need to teach it instructions
```

### Why Start from Pre-trained?

| Approach | Starting Point | Training Time | Final Quality |
|----------|---------------|---------------|---------------|
| From scratch | Random weights | Weeks | Poor |
| Pre-trained | Knows language | Hours | Good |
| Pre-trained + instruction tuned | Knows language + instructions | Hours | Excellent |

### Important Takeaways
- Always start instruction fine-tuning from a pre-trained model
- The pre-trained model provides language understanding
- Instruction fine-tuning teaches the "assistant" behavior
- This two-stage approach (pretrain → instruct) is the industry standard

---

## Video 41: LLM Fine-tuning Training Loop — Coded from Scratch

### Overview
This video implements the complete training loop for instruction fine-tuning, putting together all components.

### Instruction Fine-tuning Trainer

```python
class InstructionTrainer:
    """
    Trainer for instruction fine-tuning.
    
    Similar to pretraining but:
    - Uses instruction-formatted data
    - Only computes loss on response portion
    - Typically uses lower learning rate
    - Fewer epochs needed (1-3 usually sufficient)
    """
    
    def __init__(self, model, train_loader, val_loader,
                 learning_rate=2e-5, num_epochs=3, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        
        for batch in self.train_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Forward
            logits = self.model(input_ids)
            
            # Loss (only on response portion, -100 labels ignored)
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def evaluate(self):
        self.model.eval()
        total_loss = 0.0
        
        for batch in self.val_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            logits = self.model(input_ids)
            loss = self.loss_fn(
                logits.view(-1, logits.size(-1)),
                labels.view(-1)
            )
            total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def train(self, num_epochs):
        print(f"Instruction fine-tuning for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch()
            val_loss = self.evaluate()
            
            print(f"Epoch {epoch+1}: "
                  f"train_loss={train_loss:.4f}, "
                  f"val_loss={val_loss:.4f}")
        
        return self.model
```

### Using the Fine-tuned Model

```python
def ask_model(model, tokenizer, question, device='cuda'):
    """Ask the instruction-tuned model a question."""
    model.eval()
    
    # Format as instruction
    prompt = format_alpaca_prompt(question, "", output=None)
    input_ids = tokenizer.encode(prompt)
    input_tensor = torch.tensor([input_ids], device=device)
    
    # Generate response
    with torch.no_grad():
        for _ in range(100):  # Max 100 tokens
            logits = model(input_tensor)
            next_token = sample_token(
                logits[0, -1, :],
                temperature=0.8,
                top_k=50,
                top_p=0.95
            )
            
            input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
            
            # Stop if we generate the EOS token or a new ###
            if next_token.item() in [tokenizer.eot_token]:
                break
    
    # Extract just the response
    full_text = tokenizer.decode(input_tensor[0].tolist())
    response = full_text.split("### Response:\n")[-1].strip()
    
    return response

# Test
response = ask_model(model, tokenizer, "What is machine learning?")
print(response)
```

### Hyperparameters for Instruction Fine-tuning

| Parameter | Value | Why |
|-----------|-------|-----|
| Learning rate | 1e-5 to 5e-5 | Lower than pretraining (don't overwrite knowledge) |
| Epochs | 1-3 | Instruction tuning overfits quickly |
| Batch size | 4-8 | Limited by memory |
| Max seq length | 512 | Most instructions fit |
| Weight decay | 0.01 | Light regularization |

### Important Takeaways
- Instruction fine-tuning trains the model to follow explicit instructions
- Only the response portion contributes to loss (-100 mask for instruction)
- Use lower learning rate than pretraining to preserve language knowledge
- 1-3 epochs is usually sufficient (overfits quickly)
- The Alpaca format (### Instruction/Input/Response) is standard
- Starting from pre-trained weights is essential
- This transforms a base model into a helpful assistant

---

*End of Chapter 8 — Next: Chapter 9 covers Evaluation and Summary (Videos 42-43)*
