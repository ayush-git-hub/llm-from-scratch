"""
Chapter 9: Evaluation and Summary
==================================

Evaluation utilities, model export, and a recap of everything built.

Videos covered:
  - Video 42: Evaluating Fine-tuned LLM using Ollama
  - Video 43: Complete Series Summary
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional
import json
import os


# ============================================================
# Video 42: Model Export for Ollama
# ============================================================

def export_model_for_ollama(model: nn.Module,
                              tokenizer,
                              output_dir: str = './ollama_export',
                              model_name: str = 'my-gpt2') -> str:
    """
    Export a fine-tuned model for use with Ollama.
    
    Creates:
    - pytorch_model.bin: Model weights
    - tokenizer.json: Tokenizer data
    - Modelfile: Ollama configuration
    - README.txt: Setup instructions
    
    Args:
        model: The fine-tuned model
        tokenizer: Tokenizer instance
        output_dir: Export directory
        model_name: Name for the Ollama model
    
    Returns:
        Path to export directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save model weights
    weights_path = os.path.join(output_dir, 'pytorch_model.bin')
    torch.save(model.state_dict(), weights_path)
    
    # 2. Save model config
    config = {
        'vocab_size': getattr(model, 'vocab_size', 50257),
        'n_positions': getattr(model, 'n_positions', 1024),
        'n_layer': len(model.blocks) if hasattr(model, 'blocks') else 12,
        'n_head': model.blocks[0].attn.n_heads if hasattr(model, 'blocks') else 12,
        'n_embd': getattr(model, 'n_embd', 768),
    }
    
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # 3. Save tokenizer info
    tokenizer_info = {
        'vocab_size': tokenizer.vocab_size if hasattr(tokenizer, 'vocab_size') else 50257,
        'encoding_name': getattr(tokenizer, 'encoding_name', 'gpt2'),
    }
    
    with open(os.path.join(output_dir, 'tokenizer_info.json'), 'w') as f:
        json.dump(tokenizer_info, f, indent=2)
    
    # 4. Create Ollama Modelfile
    modelfile_content = f"""# Modelfile for {model_name}
# Generated from custom fine-tuned GPT-2 model

FROM ./pytorch_model.bin

# Model parameters
PARAMETER temperature 0.8
PARAMETER top_k 50
PARAMETER top_p 0.95
PARAMETER num_ctx 1024

# System prompt
SYSTEM """You are a helpful AI assistant created through fine-tuning.
Answer questions accurately and concisely. If you're unsure about something,
say so rather than making up information."""
"""
    
    with open(os.path.join(output_dir, 'Modelfile'), 'w') as f:
        f.write(modelfile_content)
    
    # 5. Create setup instructions
    readme = f"""# Ollama Model Export: {model_name}

## Files
- pytorch_model.bin: Model weights
- config.json: Model configuration
- tokenizer_info.json: Tokenizer metadata
- Modelfile: Ollama configuration

## Setup Instructions

### Option 1: Direct Ollama Import (if supported)
```bash
ollama create {model_name} -f {output_dir}/Modelfile
ollama run {model_name}
```

### Option 2: Convert via llama.cpp
1. Install llama.cpp: https://github.com/ggerganov/llama.cpp
2. Convert PyTorch weights to GGUF:
   ```bash
   python convert.py {output_dir}/pytorch_model.bin
   ```
3. Create Ollama model:
   ```bash
   ollama create {model_name} -f {output_dir}/Modelfile
   ```

### Option 3: Use with transformers library
```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained('{output_dir}')
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
```

## Model Info
- Vocab size: {config['vocab_size']:,}
- Layers: {config['n_layer']}
- Heads: {config['n_head']}
- Embedding dim: {config['n_embd']}
"""
    
    with open(os.path.join(output_dir, 'README.txt'), 'w') as f:
        f.write(readme)
    
    # Print summary
    weights_size = os.path.getsize(weights_path) / (1024 * 1024)
    print(f"Model exported to: {output_dir}")
    print(f"  Weights: {weights_size:.1f} MB")
    print(f"  Config: {config}")
    print(f"\nTo use with Ollama:")
    print(f"  ollama create {model_name} -f {output_dir}/Modelfile")
    print(f"  ollama run {model_name}")
    
    return output_dir


# ============================================================
# Evaluation Suite
# ============================================================

class ModelEvaluator:
    """
    Comprehensive evaluation suite for fine-tuned models.
    """
    
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    @torch.no_grad()
    def evaluate_perplexity(self, texts: List[str]) -> float:
        """Evaluate perplexity on a list of texts."""
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        for text in texts:
            tokens = self.tokenizer.encode(text)
            if len(tokens) < 2:
                continue
            
            input_ids = torch.tensor([tokens], device=self.device)
            logits = self.model(input_ids)
            
            # Compute loss
            loss = F.cross_entropy(
                logits[0, :-1, :].view(-1, logits.size(-1)),
                input_ids[0, 1:].view(-1),
                reduction='sum'
            )
            
            total_loss += loss.item()
            total_tokens += len(tokens) - 1
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        return torch.exp(torch.tensor(avg_loss)).item()
    
    @torch.no_grad()
    def test_generation(self, 
                       prompts: List[str],
                       max_tokens: int = 50,
                       temperature: float = 0.8) -> List[Dict]:
        """Test generation quality with various prompts."""
        self.model.eval()
        results = []
        
        for prompt in prompts:
            input_ids = self.tokenizer.encode(prompt)
            input_tensor = torch.tensor([input_ids], device=self.device)
            
            # Generate
            for _ in range(max_tokens):
                logits = self.model(input_tensor)
                next_logits = logits[0, -1, :] / temperature
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
                
                if input_tensor.size(1) > 1024:
                    break
            
            generated = self.tokenizer.decode(input_tensor[0].tolist())
            
            results.append({
                'prompt': prompt,
                'generated': generated,
                'prompt_length': len(prompt),
                'generated_length': len(generated) - len(prompt)
            })
        
        return results
    
    def run_full_evaluation(self, test_texts: List[str], test_prompts: List[str]) -> dict:
        """Run complete evaluation suite."""
        print("=" * 60)
        print("Full Model Evaluation")
        print("=" * 60)
        
        # 1. Perplexity
        print("\n1. Computing perplexity...")
        ppl = self.evaluate_perplexity(test_texts)
        print(f"   Perplexity: {ppl:.2f}")
        
        # 2. Generation quality
        print("\n2. Testing generation...")
        gen_results = self.test_generation(test_prompts)
        
        for result in gen_results:
            print(f"\n   Prompt: {result['prompt'][:60]}...")
            gen = result['generated'][len(result['prompt']):][:100]
            print(f"   Generated: {gen}...")
        
        # 3. Parameter count
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\n3. Model statistics:")
        print(f"   Total parameters: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"   Trainable parameters: {trainable_params:,}")
        
        return {
            'perplexity': ppl,
            'generation_results': gen_results,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
        }


# ============================================================
# Video 43: Series Summary — What We Built
# ============================================================

def print_series_summary():
    """Print a complete summary of everything built in this series."""
    
    summary = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                  BUILDING LLMs FROM SCRATCH — COMPLETE SUMMARY               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  PHASE 1: FOUNDATIONS (Videos 1-6)                                           ║
║  ─────────────────────────────────                                           ║
║  • Introduction to LLMs and generative AI                                    ║
║  • Pretraining vs fine-tuning paradigm                                       ║
║  • The transformer architecture and why it replaced RNNs                     ║
║  • How GPT-3 works (scale, in-context learning, emergent abilities)          ║
║  • Complete pipeline for building an LLM from scratch                        ║
║                                                                              ║
║  PHASE 2: DATA PIPELINE (Videos 7-12)                                        ║
║  ─────────────────────────────────────                                       ║
║  • Built a tokenizer from scratch (character, word, BPE levels)              ║
║  • Byte Pair Encoding algorithm and tiktoken usage                           ║
║  • Creating (input, target) pairs with sliding windows                       ║
║  • Token embeddings: converting integers to vectors                          ║
║  • Positional embeddings: encoding sequence position                         ║
║  • Complete data preprocessing pipeline                                      ║
║                                                                              ║
║  PHASE 3: ATTENTION MECHANISM (Videos 13-18)                                 ║
║  ─────────────────────────────────────────────                               ║
║  • Simplified attention (dot products, no learned weights)                   ║
║  • Self-attention with Q, K, V projection matrices                         ║
║  • Causal (masked) self-attention for autoregressive models                  ║
║  • Multi-head attention: parallel attention computations                     ║
║  • Complete mathematical analysis of attention complexity                    ║
║                                                                              ║
║  PHASE 4: MODEL ARCHITECTURE (Videos 19-24)                                  ║
║  ────────────────────────────────────────────                                ║
║  • Layer normalization for training stability                                ║
║  • GELU activation function (vs ReLU)                                        ║
║  • Residual (shortcut) connections for deep networks                         ║
║  • The transformer block: attention + FFN + residuals                        ║
║  • Complete GPT-2 model: 124M parameters, 12 layers                          ║
║                                                                              ║
║  PHASE 5: TRAINING (Videos 25-28)                                            ║
║  ─────────────────────────────────                                           ║
║  • Next-token prediction and the forward pass                                ║
║  • Cross-entropy loss and perplexity                                         ║
║  • Evaluation on real datasets                                               ║
║  • Complete training loop: AdamW, grad clipping, LR scheduling               ║
║                                                                              ║
║  PHASE 6: INFERENCE (Videos 29-32)                                           ║
║  ─────────────────────────────────                                           ║
║  • Temperature scaling for controlling randomness                            ║
║  • Top-k and top-p (nucleus) sampling                                       ║
║  • Saving and loading model checkpoints                                      ║
║  • Loading OpenAI's pre-trained GPT-2 weights                                ║
║                                                                              ║
║  PHASE 7: CLASSIFICATION FINE-TUNING (Videos 33-36)                          ║
║  ─────────────────────────────────────────────────                           ║
║  • Classification head architecture                                          ║
║  • Spam detection example                                                    ║
║  • Freezing base model vs full fine-tuning                                   ║
║  • Layer-wise learning rates                                                 ║
║                                                                              ║
║  PHASE 8: INSTRUCTION FINE-TUNING (Videos 37-41)                             ║
║  ────────────────────────────────────────────────                            ║
║  • The Alpaca prompt format                                                  ║
║  • Response-only loss masking                                                ║
║  • Data batching for instruction tuning                                      ║
║  • Loading pre-trained weights before fine-tuning                            ║
║  • Complete instruction fine-tuning training loop                            ║
║                                                                              ║
║  PHASE 9: EVALUATION & SUMMARY (Videos 42-43)                                ║
║  ──────────────────────────────────────────────                              ║
║  • Model export for Ollama deployment                                        ║
║  • Interactive evaluation                                                    ║
║  • Complete series recap                                                     ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                          WHAT YOU CAN NOW DO                                  ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  ✓ Understand every component of transformer LLMs                          ║
║  ✓ Implement GPT-2 from scratch in PyTorch                                   ║
║  ✓ Tokenize text using Byte Pair Encoding                                    ║
║  ✓ Train an LLM on custom data                                               ║
║  ✓ Generate text with temperature, top-k, and top-p sampling               ║
║  ✓ Load and use pre-trained weights from OpenAI                              ║
║  ✓ Fine-tune for classification tasks                                        ║
║  ✓ Fine-tune for instruction following                                     ║
║  ✓ Evaluate model quality quantitatively and qualitatively                   ║
║  ✓ Export models for deployment with Ollama                                  ║
║                                                                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                            NEXT STEPS                                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                              ║
║  • Explore larger GPT-2 variants (Medium 350M, Large 774M, XL 1.5B)        ║
║  • Learn LoRA/QLoRA for efficient fine-tuning                                ║
║  • Study RLHF (Reinforcement Learning from Human Feedback)                   ║
║  • Implement Retrieval-Augmented Generation (RAG)                            ║
║  • Explore different architectures (LLaMA, Mistral, BERT, T5)              ║
║  • Deploy models in production with quantization                             ║
║  • Contribute to open-source LLM projects                                    ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
    print(summary)


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":
    print_series_summary()
    
    print("\n" + "=" * 60)
    print("Quick Reference: Key Formulas")
    print("=" * 60)
    
    formulas = {
        "Attention": "softmax(Q @ K.T / sqrt(d_k)) @ V",
        "GELU": "x * Φ(x) where Φ is standard normal CDF",
        "LayerNorm": "(x - mean) / sqrt(var + ε) * γ + β",
        "Cross-Entropy": "-log(P(correct_token))",
        "Perplexity": "exp(cross_entropy_loss)",
        "Temperature": "logits' = logits / T",
        "Top-p": "Keep tokens until cumsum(prob) ≤ p",
    }
    
    for name, formula in formulas.items():
        print(f"  {name:15s}: {formula}")
    
    print("\n✓ Series complete! You now know how to build LLMs from scratch.")
