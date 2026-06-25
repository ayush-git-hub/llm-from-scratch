# Chapter 9: Evaluation and Summary

---

## Video 42: Evaluating Fine-tuned LLM using Ollama

### Overview
This video demonstrates how to evaluate a fine-tuned LLM using Ollama — a tool for running LLMs locally. We export our model to Ollama's format and test it interactively.

### What is Ollama?

Ollama is a tool for running large language models locally:
- Easy model management (download, run, switch)
- Supports various models (Llama, Mistral, Gemma, etc.)
- Can import custom fine-tuned models
- Provides a chat interface

### Exporting to Ollama Format

To use our fine-tuned model with Ollama:

```python
def export_for_ollama(model, tokenizer, output_dir='./ollama_model'):
    """
    Export fine-tuned model to Ollama-compatible format.
    
    Ollama uses GGUF format (a binary format for LLMs).
    We need to convert our PyTorch weights to GGUF.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save PyTorch weights
    torch.save(model.state_dict(), f'{output_dir}/pytorch_model.pt')
    
    # 2. Save tokenizer
    tokenizer_data = {
        'vocab': {k: v for k, v in tokenizer.token_to_id.items()},
        'merges': tokenizer.merges if hasattr(tokenizer, 'merges') else []
    }
    with open(f'{output_dir}/tokenizer.json', 'w') as f:
        json.dump(tokenizer_data, f)
    
    # 3. Create Modelfile for Ollama
    modelfile = f"""FROM ./pytorch_model.pt
PARAMETER temperature 0.8
PARAMETER top_k 50
PARAMETER top_p 0.95
SYSTEM "You are a helpful AI assistant."
    """
    
    with open(f'{output_dir}/Modelfile', 'w') as f:
        f.write(modelfile)
    
    print(f"Model exported to {output_dir}")
    print(f"To use with Ollama:")
    print(f"  1. Convert to GGUF format (use llama.cpp)")
    print(f"  2. ollama create my-model -f {output_dir}/Modelfile")
    print(f"  3. ollama run my-model")
```

### Evaluating with Ollama

Once the model is loaded in Ollama:

```bash
# Start Ollama with your model
ollama run my-finetuned-model

# Interactive evaluation
>>> What is machine learning?
[Model generates response]

>>> Explain neural networks simply.
[Model generates response]

>>> Can you help me write a Python function?
[Model generates response]
```

### Quantitative Evaluation

```python
def run_ollama_evaluation(model_name, test_questions):
    """
    Evaluate model by asking questions and scoring responses.
    
    In practice, you'd use Ollama's Python API or subprocess calls.
    """
    import subprocess
    import json
    
    results = []
    
    for question in test_questions:
        # Call Ollama
        response = subprocess.run(
            ['ollama', 'run', model_name, question],
            capture_output=True, text=True, timeout=30
        )
        
        answer = response.stdout.strip()
        
        results.append({
            'question': question,
            'answer': answer,
        })
        
        print(f"Q: {question}")
        print(f"A: {answer[:200]}...")
        print("-" * 50)
    
    return results
```

### Evaluation Criteria

When evaluating, look for:

1. **Relevance**: Does the answer address the question?
2. **Accuracy**: Is the information correct?
3. **Coherence**: Is the response well-structured?
4. **Helpfulness**: Does it actually help the user?
5. **Safety**: Does it avoid harmful content?
6. **Format compliance**: Does it follow the instruction format?

### Important Takeaways
- Ollama provides an easy way to run and evaluate LLMs locally
- Export your model to GGUF format for compatibility
- Interactive evaluation gives insights that metrics can't
- Test with diverse prompts covering different capabilities
- Both quantitative metrics and qualitative assessment are needed

---

## Video 43: Build LLMs from Scratch — 20 Minutes Summary

### Overview
This video summarizes the entire series in 20 minutes, recapping the key concepts and providing a high-level view of the complete journey.

### The Complete Journey

```
┌──────────────────────────────────────────────────────────────┐
│  PHASE 1: FOUNDATIONS (Videos 1-6)                            │
│  • What are LLMs and how they work                            │
│  • Transformers and the attention mechanism                   │
│  • Pretraining vs fine-tuning                                 │
│  • The GPT architecture                                       │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 2: DATA PIPELINE (Videos 7-12)                         │
│  • Tokenization with Byte Pair Encoding (BPE)                 │
│  • Building a tokenizer from scratch                          │
│  • Creating training data with sliding windows                │
│  • Token and positional embeddings                            │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 3: ATTENTION MECHANISM (Videos 13-18)                  │
│  • Simplified attention (no trainable weights)                │
│  • Self-attention with Q, K, V matrices                       │
│  • Causal (masked) self-attention                             │
│  • Multi-head attention                                       │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 4: MODEL ARCHITECTURE (Videos 19-24)                   │
│  • Layer normalization                                        │
│  • GELU activation function                                   │
│  • Residual (shortcut) connections                            │
│  • The transformer block                                      │
│  • Complete GPT-2 (124M parameters)                           │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 5: TRAINING (Videos 25-28)                             │
│  • Next-token prediction                                      │
│  • Cross-entropy loss and perplexity                          │
│  • The complete training loop                                 │
│  • AdamW optimizer, gradient clipping, LR scheduling          │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 6: INFERENCE (Videos 29-32)                            │
│  • Temperature scaling                                        │
│  • Top-k and top-p (nucleus) sampling                       │
│  • Saving and loading model weights                           │
│  • Loading OpenAI's pre-trained GPT-2 weights                 │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 7: CLASSIFICATION FINE-TUNING (Videos 33-36)          │
│  • Adding a classification head                               │
│  • Spam detection example                                     │
│  • Freezing base model for efficiency                         │
│  • Layer-wise learning rates                                  │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 8: INSTRUCTION FINE-TUNING (Videos 37-41)              │
│  • The Alpaca prompt format                                   │
│  • Response-only loss masking                                 │
│  • Loading pre-trained weights                                │
│  • Training loop for instruction following                    │
└──────────────────────────────────────────────────────────────┘
                              ↓
┌──────────────────────────────────────────────────────────────┐
│  PHASE 9: EVALUATION & DEPLOYMENT (Videos 42-43)              │
│  • Evaluating with Ollama                                     │
│  • Interactive testing                                        │
│  • Summary and next steps                                     │
└──────────────────────────────────────────────────────────────┘
```

### Key Concepts Recap

#### The Transformer
- **Self-attention**: Tokens communicate with each other via Q, K, V
- **Multi-head**: Multiple attention operations in parallel
- **Causal mask**: Prevents looking at future tokens (for generation)
- **FFN**: Processes each token independently after attention
- **Residuals + LayerNorm**: Enable training deep networks

#### Training
- **Objective**: Next-token prediction (cross-entropy loss)
- **Optimizer**: AdamW with weight decay
- **Stability**: Gradient clipping + Pre-LN + learning rate scheduling
- **Data**: Lots of text, tokenized with BPE

#### Fine-tuning
- **Classification**: Add Linear head, use last token's hidden state
- **Instruction**: Format as ### Instruction/Input/Response, mask instruction in loss
- **Strategy**: Lower LR, fewer epochs, freeze or use layer-wise LR

#### Inference
- **Temperature**: Controls randomness (0 = deterministic, 1 = balanced)
- **Top-k/p**: Filters unlikely tokens for quality generation
- **Generation**: Autoregressive — predict one token, append, repeat

### What You've Built

By completing this series, you have:

1. ✅ **Implemented a tokenizer** using Byte Pair Encoding
2. ✅ **Built token and positional embeddings** from scratch
3. ✅ **Coded self-attention** (simplified, QKV, causal, multi-head)
4. ✅ **Assembled transformer blocks** with LayerNorm, GELU, and residuals
5. ✅ **Constructed a complete GPT-2** (124M parameters)
6. ✅ **Implemented the training loop** with AdamW and LR scheduling
7. ✅ **Created generation code** with temperature, top-k, and top-p
8. ✅ **Loaded OpenAI's pre-trained weights** into your implementation
9. ✅ **Fine-tuned for classification** (spam detection)
10. ✅ **Fine-tuned for instruction following** (Alpaca format)
11. ✅ **Evaluated models** using Ollama

### Next Steps

After this series, consider:

1. **Scale up**: Try larger GPT-2 variants (Medium, Large, XL)
2. **Different architectures**: Explore LLaMA, Mistral, BERT, T5
3. **Advanced techniques**:
   - LoRA/QLoRA for efficient fine-tuning
   - Reinforcement Learning from Human Feedback (RLHF)
   - Retrieval-Augmented Generation (RAG)
4. **Specialized applications**:
   - Code generation (train on GitHub data)
   - Medical/legal domain adaptation
   - Multilingual models
5. **Production deployment**:
   - Model quantization (INT8, INT4)
   - ONNX/TensorRT export
   - API serving with vLLM or TensorRT-LLM

### Important Takeaways
- You now understand every component of a transformer LLM
- Building from scratch provides deep intuition that using APIs cannot
- The skills transfer to any modern LLM architecture
- Fine-tuning is the most practical skill for applying LLMs to real problems
- The field is evolving rapidly — keep learning and experimenting!

---

*Congratulations! You've completed the entire "Building LLMs from Scratch" series!*
