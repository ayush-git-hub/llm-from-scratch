# Chapter 1: Introduction and Foundations

---

## Video 01: Building LLMs from Scratch — Series Introduction

### Overview
This video introduces the complete series on building Large Language Models from scratch. The instructor (Dr. Raj from Vizuara, MIT PhD) outlines the journey from understanding basic concepts to implementing a fully functional LLM, including pretraining and fine-tuning.

### Key Topics Covered

#### 1. What You Will Build
By the end of this series, you will have built:
- A complete GPT-2 style transformer model (124 million parameters)
- A tokenizer from scratch using Byte Pair Encoding (BPE)
- The entire data preprocessing pipeline
- A pretraining loop for training on custom datasets
- Classification fine-tuning for specific tasks (spam detection)
- Instruction fine-tuning following the Alpaca format

#### 2. Open Source vs Closed Source LLMs

| Aspect | Open Source | Closed Source |
|--------|------------|---------------|
| **Examples** | LLaMA, Mistral, Falcon | GPT-4, Claude, Gemini |
| **Model Weights** | Publicly available | Proprietary |
| **Customization** | Full control over architecture | Limited to API parameters |
| **Privacy** | Data stays on your hardware | Data sent to external servers |
| **Cost** | Compute costs only | Per-token API pricing |
| **Transparency** | Full visibility into internals | Black box |

**Key Insight**: Open source models let you understand, modify, and deploy models on your own terms. This series focuses on open-source principles.

#### 3. What is Generative AI?

Generative AI refers to models that can create new content:
- **Text**: LLMs (GPT, LLaMA) generate human-like text
- **Images**: Diffusion models (Stable Diffusion, DALL-E) create images
- **Audio**: Models generate music or speech
- **Code**: Specialized models write programming code

**How LLMs Work at a High Level**:
1. **Tokenization**: Break input text into small pieces (tokens)
2. **Embedding**: Convert tokens to numerical vectors
3. **Processing**: Pass through transformer layers to build representations
4. **Prediction**: Generate the next token(s) based on context
5. **Decoding**: Convert predicted tokens back to human-readable text

**The Core Idea**: LLMs are simply "next-token prediction" machines. Given a sequence of tokens, they predict what comes next, one token at a time. This simple objective, when scaled up with massive data and compute, produces emergent capabilities like reasoning, translation, and code generation.

### Demonstration
The instructor demonstrates a working LLM generating coherent text, showing what's possible by the end of the series. This serves as motivation for the journey ahead.

### Important Takeaways
- You don't need a PhD to build LLMs — just dedication and systematic learning
- Building from scratch gives you deep intuition that using APIs cannot provide
- Understanding the internals helps you debug, optimize, and innovate
- The series is hands-on: every concept is accompanied by Python code

---

## Video 02: Large Language Models (LLM) Basics

### Overview
This video covers the fundamental concepts behind LLMs — what they are, how they're trained, key terminology, and the architectural innovations that made them possible.

### What Are Large Language Models?

An LLM is a neural network trained on vast amounts of text data to understand and generate human language. The "Large" refers to:
- **Model size**: Billions (even trillions) of parameters
- **Training data**: Trillions of tokens from books, web pages, code
- **Compute**: Thousands of GPUs training for weeks or months

### Key Terms and Concepts

#### Parameters
- **Parameters** are the learnable values (weights and biases) in a neural network
- They store what the model has learned during training
- GPT-3 has 175B parameters; GPT-2 (our target) has 124M parameters
- More parameters generally mean more capacity to learn, but also need more data

#### Tokens
- The basic unit of text for an LLM
- Can be words, subwords, or characters
- Example: "Hello world" → ["Hello", " world"] or ["He", "ll", "o", " wo", "rl", "d"]
- English text averages ~1.3 tokens per word

#### Context Window
- The maximum number of tokens the model can process at once
- GPT-2: 1,024 tokens
- Modern models: 128K+ tokens (e.g., GPT-4 Turbo)
- Longer context allows the model to "remember" more of the conversation

#### Inference
- The process of generating text using a trained model
- Also called "forward pass" or "generation"
- Key hyperparameters:
  - **Temperature**: Controls randomness (0 = deterministic, >1 = creative)
  - **Top-k**: Limits sampling to the k most likely tokens
  - **Top-p (nucleus sampling)**: Samples from the smallest set of tokens whose cumulative probability exceeds p

### Types of Language Model Architectures

#### 1. Encoder-Only (e.g., BERT)
- Reads entire input at once (bidirectional attention)
- Great for understanding tasks: classification, sentiment analysis, NER
- Not designed for text generation

#### 2. Decoder-Only (e.g., GPT series)
- Reads left-to-right (causal/autoregressive attention)
- Designed for text generation
- Can be adapted for any task by framing as text completion
- **This is what we build in this series**

#### 3. Encoder-Decoder (e.g., T5, BART)
- Encoder processes input, decoder generates output
- Great for translation, summarization
- Separate components for source and target

### The Training Pipeline at a Glance

```
Raw Text Data → Tokenization → Numericalization → Model Training → Trained LLM
                                              ↓
                                    Next Token Prediction
```

### What Makes LLMs "Intelligent"?

LLMs don't truly "understand" language — they learn statistical patterns:
1. **Pattern Matching**: Recognize grammatical structures from training data
2. **Context Awareness**: Attention mechanism lets them focus on relevant parts
3. **In-Context Learning**: Can pick up patterns from examples in the prompt (few-shot learning)
4. **Emergent Abilities**: Capabilities that appear only at scale (chain-of-thought reasoning)

### Important Takeaways
- LLMs are decoder-only transformers trained to predict the next token
- Scale (parameters + data + compute) is the primary driver of capability
- Understanding the architecture helps you use and modify LLMs effectively
- The decoder-only design (GPT-style) is the dominant architecture for generative AI

---

## Video 03: Pretraining LLMs vs Finetuning LLMs

### Overview
This video explains the two major phases of creating a production-ready LLM: pretraining (learning general language understanding) and fine-tuning (specializing for specific tasks).

### The Two-Stage Training Paradigm

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Pretraining   │────▶│   Base Model     │────▶│   Finetuning    │
│  (General Knowledge)  │     │  (General Purpose)    │  (Specialized)  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
       Massive data            Foundation               Task-specific
       Broad objective          model                   data & objective
```

### Stage 1: Pretraining

**Goal**: Teach the model general language understanding, world knowledge, reasoning, and writing ability.

**Data**: Massive, diverse corpus (hundreds of billions to trillions of tokens)
- Web pages (Common Crawl, C4)
- Books (BooksCorpus, Gutenberg)
- Code (GitHub repositories)
- Scientific papers (arXiv, PubMed)
- Wikipedia

**Objective**: Next Token Prediction
```
Input:  "The capital of France is"
Target: " Paris"
Loss:   CrossEntropyLoss(predicted_token, "Paris")
```

**Compute**: Extremely expensive
- GPT-3 training: ~3.14 × 10²³ FLOPs, thousands of GPUs for weeks
- Not feasible for individuals; we'll use smaller scale demonstrations

**What the model learns**:
- Grammar and syntax
- Factual knowledge (people, places, concepts)
- Reasoning patterns
- Code structure
- Style and tone variations

**Output**: A "base model" or "foundation model" — capable but not aligned to specific tasks.

### Stage 2: Finetuning

**Goal**: Adapt the pretrained model to specific tasks or behaviors.

**Why Fine-tune?**
- Pretrained models are generalists, not specialists
- Raw models may not follow instructions well
- Need to adapt to domain-specific language (medical, legal, etc.)
- Align model behavior with human preferences

**Types of Fine-tuning**:

#### 1. Supervised Fine-Tuning (SFT)
- Train on (input, output) pairs showing desired behavior
- Example: `{prompt: "Translate to French: Hello", response: "Bonjour"}`
- Used for instruction following

#### 2. Classification Fine-Tuning
- Add a classification head on top of the model
- Train to predict labels (spam/ham, positive/negative, etc.)
- Efficient: only train the new head or use LoRA

#### 3. Instruction Fine-Tuning
- Format data as instruction-following examples
- Popular format: Alpaca `{instruction, input, output}`
- Teaches the model to follow human instructions

#### 4. RLHF (Reinforcement Learning from Human Feedback)
- Train a reward model on human preferences
- Use PPO (Proximal Policy Optimization) to optimize the LLM
- Used by ChatGPT, Claude for alignment
- Beyond the scope of this series but mentioned for completeness

### Parameter-Efficient Fine-Tuning (PEFT)

Not all parameters need to be updated during fine-tuning:

| Method | Approach | Trainable Parameters |
|--------|----------|---------------------|
| **Full Fine-tuning** | Update all parameters | 100% |
| **LoRA** | Low-rank adaptation matrices | ~0.1-1% |
| **Prompt Tuning** | Learn soft prompt embeddings | <0.01% |
| **Adapter Layers** | Small bottleneck layers | ~1-5% |

**LoRA (Low-Rank Adaptation)** — Most Popular:
- Instead of updating weight matrix W, learn ΔW = BA where B, A are low-rank
- Rank r typically 4-64
- Massive savings: 175B model → train only millions of parameters
- Can swap different LoRA adapters for different tasks

### Pretraining vs Finetuning: Comparison Table

| Aspect | Pretraining | Finetuning |
|--------|------------|------------|
| **Data Size** | Trillions of tokens | Thousands to millions |
| **Compute** | Thousands of GPUs | Single GPU often sufficient |
| **Duration** | Weeks/months | Hours to days |
| **Objective** | Next token prediction | Task-specific loss |
| **Cost** | Millions of dollars | Affordable |
| **Output** | General base model | Specialized model |
| **Who does it?** | Big tech companies | Practitioners, researchers |

### Important Takeaways
- Pretraining creates general knowledge; fine-tuning creates specialization
- Most practitioners never pretrain from scratch — they fine-tune existing models
- This series teaches both so you understand the full picture
- LoRA and other PEFT methods make fine-tuning accessible
- Understanding both phases is crucial for production LLM applications

---

## Video 04: What Are Transformers?

### Overview
This video introduces the transformer architecture — the foundational neural network design that powers all modern LLMs. It covers why transformers were needed, how they work at a high level, and their key components.

### Before Transformers: The Problem with RNNs

Recurrent Neural Networks (RNNs, LSTMs, GRUs) processed text sequentially:
```
"The cat sat..."
 ↑→↑→↑→
 h1→h2→h3→
```

**Problems**:
- **Slow**: Cannot parallelize — must process tokens one by one
- **Vanishing gradients**: Long-range dependencies are lost
- **Memory bottleneck**: All information compressed into a single hidden state

### The Transformer Revolution ("Attention Is All You Need", 2017)

Vaswani et al. proposed replacing recurrence with **self-attention**:
- Process all tokens simultaneously (parallelizable)
- Direct connections between any two tokens (no information bottleneck)
- Scales efficiently to modern hardware (GPUs/TPUs love matrix multiplications)

### High-Level Architecture

```
Input Text → [Tokenizer] → Tokens → [Embeddings] → Vectors
                                                  ↓
                    ┌─────────────────────────────────────────┐
                    │           Transformer Block × N          │
                    │  ┌─────────────────────────────────────┐│
                    │  │  Multi-Head Self-Attention           ││
                    │  │  (tokens talk to each other)         ││
                    │  └─────────────────────────────────────┘│
                    │  ┌─────────────────────────────────────┐│
                    │  │  Feed-Forward Network (FFN)          ││
                    │  │  (process each token independently)  ││
                    │  └─────────────────────────────────────┘│
                    └─────────────────────────────────────────┘
                                                  ↓
                                         [Output Head]
                                                  ↓
                                          Next Token
```

### Core Components

#### 1. Self-Attention Mechanism
The heart of the transformer. Each token "looks at" all other tokens and decides which ones are most relevant.

**Analogy**: Reading a sentence, your attention jumps between words:
- In "The cat sat on the mat because **it** was tired", "it" attends strongly to "cat"
- Attention weights encode these relationships

**Computation**:
```
Query (Q): "What am I looking for?"
Key (K):   "What do I contain?"
Value (V): "What information do I have?"

Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

#### 2. Multi-Head Attention
Instead of one attention computation, run multiple in parallel:
- Each "head" can learn different types of relationships
- One head might track subject-verb agreement
- Another might track coreference (which noun "it" refers to)
- GPT-2 small: 12 attention heads

#### 3. Feed-Forward Network (FFN)
- Applied independently to each token after attention
- Two linear transformations with a non-linear activation (GELU)
- Expands and then compresses the representation
- Formula: FFN(x) = max(0, xW₁ + b₁)W₂ + b₂ (with GELU instead of ReLU in modern LLMs)

#### 4. Layer Normalization
- Normalizes across the feature dimension
- Stabilizes training and helps gradients flow
- Applied before each sub-layer (Pre-LN) or after (Post-LN)
- GPT-2 uses Pre-LN

#### 5. Positional Embeddings
- Transformers have no built-in sense of position (unlike RNNs)
- Need to inject position information
- GPT-2 uses **learned positional embeddings**
- Alternative: Sinusoidal/RoPE (used in modern models)

#### 6. Residual Connections (Skip Connections)
- Add input back to output: `output = layer(input) + input`
- Helps gradients flow through deep networks
- Critical for training networks with 12+ layers

### The Transformer Block (repeated N times)

```
Input: x
  ├──→ LayerNorm(x) → MultiHeadAttention → + x (residual)
  │                                              ↓
  └──→ LayerNorm(x) → FFN → + x (residual)    ↓
                                               Output
```

GPT-2 small stacks 12 of these blocks.

### Why Transformers Scale So Well

| Property | RNN | Transformer |
|----------|-----|-------------|
| Parallelism | None | Full |
| Long-range dependencies | Poor | Excellent |
| Training speed | Slow | Fast |
| Scalability | Limited | Excellent |

### Important Takeaways
- Transformers replaced RNNs by using self-attention instead of recurrence
- The core idea: every token can directly attend to every other token
- Three key operations: attention (communication), FFN (computation), layer norm (stabilization)
- Stacking transformer blocks creates deep, powerful models
- This architecture is the foundation of GPT, BERT, T5, and virtually all modern LLMs

---

## Video 05: How Does GPT-3 Really Work?

### Overview
This video demystifies GPT-3 by explaining its architecture, training process, and capabilities. It serves as a blueprint for what we'll build (a smaller GPT-2 scale model).

### GPT-3 by the Numbers

| Specification | GPT-3 (175B) | GPT-2 (124M) — Our Target |
|--------------|-------------|---------------------------|
| **Parameters** | 175 billion | 124 million |
| **Layers** | 96 | 12 |
| **Attention Heads** | 96 | 12 |
| **Hidden Size** | 12,288 | 768 |
| **Context Length** | 2,048 tokens | 1,024 tokens |
| **Vocabulary Size** | 50,257 | 50,257 |
| **Training Data** | 300B tokens | 10B tokens |

### GPT-3 Architecture Details

#### 1. Decoder-Only Transformer
- Uses only the decoder portion of the original transformer
- Causal (autoregressive) attention — can only look at past tokens
- No encoder cross-attention (unlike T5 or BART)

#### 2. Causal Self-Attention
```
For position i, can only attend to positions 0, 1, ..., i
Mask prevents looking at future tokens (upper triangle = -∞)

Example for sequence "The cat sat":
  The  cat  sat
The  ✓    ✗    ✗
cat  ✓    ✓    ✗
sat  ✓    ✓    ✓
```

#### 3. Training Objective
```python
# Simple next-token prediction
for each position i in text:
    context = tokens[0:i]
    target = tokens[i]
    prediction = model(context)
    loss = CrossEntropy(prediction, target)
```

### GPT-3's Training Data
- **Common Crawl** (filtered): 410 billion token dataset, filtered for quality
- **WebText2**: Extended web pages
- **Books1 & Books2**: Two internet book corpora
- **Wikipedia**: English Wikipedia articles

**Data Quality Matters**: GPT-3 used aggressive filtering to remove low-quality content. Training on garbage produces garbage.

### Capabilities and Emergent Behaviors

GPT-3 demonstrated that scale unlocks surprising abilities:

#### Zero-Shot Learning
- Perform tasks with no examples: "Translate this to French: Hello"
- The model infers the task from the prompt

#### Few-Shot Learning (In-Context Learning)
```
French: Bonjour
English: Hello

French: Au revoir
English: Goodbye

French: Merci
English:
→ "Thank you" (correct!)
```
- Model learns from examples embedded in the prompt
- No parameter updates needed

#### Chain-of-Thought Reasoning
```
Q: Roger has 5 balls. He buys 2 cans of tennis balls, 
   each containing 3 balls. How many does he have now?
A: Let's think step by step. Roger starts with 5 balls.
   2 cans × 3 balls = 6 balls. 5 + 6 = 11.
   The answer is 11.
```
- Prompting the model to "think aloud" improves reasoning

### Why Does In-Context Learning Work?

The exact mechanism is still debated, but leading theories:
1. **Meta-learning**: Training on diverse tasks teaches the model to learn patterns quickly
2. **Pattern matching**: The prompt structure resembles training examples
3. **Gradient descent in disguise**: Attention updates function like implicit learning

### From GPT-3 to ChatGPT

GPT-3 → InstructGPT → ChatGPT

| Stage | What Changed |
|-------|-------------|
| GPT-3 (base) | Raw next-token prediction |
| InstructGPT | Supervised fine-tuning on instruction data |
| ChatGPT | RLHF for safety and helpfulness |

### Important Takeaways
- GPT-3 proves that "scale is all you need" — bigger models show emergent abilities
- Next-token prediction, when scaled, produces remarkable capabilities
- In-context learning is a key superpower — the model learns from the prompt itself
- Our implementation will be GPT-2 scale (124M parameters), but architecturally identical
- Understanding GPT-3 helps you understand all modern LLMs

---

## Video 06: Stages of Building an LLM from Scratch

### Overview
This video maps out the complete pipeline for building an LLM from scratch, serving as a roadmap for the entire series. It breaks down each stage with clear deliverables.

### The Complete Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 1: DATA PREPARATION                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  1. Collect raw text data (books, articles, code)                          │
│  2. Build/train a tokenizer (Byte Pair Encoding)                           │
│  3. Tokenize the entire dataset                                            │
│  4. Create input-target pairs for training                                 │
│  5. Build DataLoaders for batching                                         │
└─────────────────────────────────────────────────────────────────────────────┘
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 2: MODEL ARCHITECTURE                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  6. Implement token + positional embeddings                                 │
│  7. Code the self-attention mechanism (Q, K, V matrices)                   │
│  8. Build multi-head attention                                             │
│  9. Add layer normalization                                                │
│  10. Implement feed-forward network (FFN)                                  │
│  11. Add residual connections                                              │
│  12. Stack transformer blocks                                              │
│  13. Build the complete GPT model                                          │
└─────────────────────────────────────────────────────────────────────────────┘
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 3: PRETRAINING                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  14. Define loss function (cross-entropy for next-token prediction)        │
│  15. Choose optimizer (AdamW) and learning rate schedule                   │
│  16. Implement the training loop                                           │
│  17. Evaluate on validation set                                            │
│  18. Generate sample text during training                                  │
│  19. Save model checkpoints                                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 4: INFERENCE & GENERATION                          │
├─────────────────────────────────────────────────────────────────────────────┤
│  20. Implement greedy decoding                                             │
│  21. Add temperature scaling                                               │
│  22. Implement top-k and top-p sampling                                    │
│  23. Load pretrained weights (OpenAI GPT-2)                                │
└─────────────────────────────────────────────────────────────────────────────┘
                                      ↓
┌─────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 5: FINE-TUNING                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  24. Classification fine-tuning (spam detection)                           │
│  25. Instruction fine-tuning (Alpaca format)                               │
│  26. Evaluate fine-tuned models                                            │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Tools and Libraries We'll Use

| Library | Purpose |
|---------|---------|
| **PyTorch** | Deep learning framework |
| **tiktoken** | OpenAI's fast BPE tokenizer |
| **NumPy** | Numerical computations |
| **matplotlib** | Plotting training curves |

### Key Design Decisions

1. **PyTorch over TensorFlow/JAX**: More intuitive for educational purposes
2. **GPT-2 scale (124M)**: Trainable on single GPU, architecturally complete
3. **From scratch**: No `transformers` library — we build every component
4. **Educational clarity over optimization**: Code is readable, not production-optimized

### Project Structure

```
llm-from-scratch/
├── data/               # Training datasets
├── tokenizer.py        # BPE tokenizer implementation
├── model.py            # GPT model architecture
├── train.py            # Pretraining loop
├── generate.py         # Text generation/inference
├── finetune_classifier.py   # Classification fine-tuning
├── finetune_instruction.py  # Instruction fine-tuning
└── utils.py            # Helper functions
```

### What You'll Achieve

By the end of this series, you will:
1. **Understand** every component of a transformer LLM
2. **Implement** a complete GPT-2 model from scratch in PyTorch
3. **Train** it on real data to generate coherent text
4. **Load** OpenAI's pretrained weights
5. **Fine-tune** for classification and instruction following
6. **Evaluate** model performance quantitatively and qualitatively

### Important Takeaways
- Building an LLM is a systematic process with clear stages
- Each stage depends on the previous one — don't skip ahead
- Understanding the full pipeline gives you the ability to customize and innovate
- This roadmap guides the rest of the series — refer back to it
- The skills learned transfer to any transformer-based model (BERT, T5, LLaMA, etc.)

---

*End of Chapter 1 — Next: Chapter 2 covers Tokenization and Data Preprocessing (Videos 7-12)*
