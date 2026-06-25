"""
Chapter 2: Tokenization and Data Preprocessing
==============================================

Complete implementation of tokenization and data preparation
for training LLMs from scratch.

Videos covered:
  - Video 07: Code a Tokenizer from Scratch
  - Video 08: The GPT Tokenizer — Byte Pair Encoding
  - Video 09: Input-Target Pairs with DataLoader
  - Video 10: Token Embeddings
  - Video 11: Positional Embeddings
  - Video 12: The Complete Data Preprocessing Pipeline
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import re
import json
import pickle
from typing import List, Tuple, Optional, Union
import tiktoken  # OpenAI's BPE tokenizer


# ============================================================
# Video 07: Simple Character-Level Tokenizer (from scratch)
# ============================================================

class CharacterTokenizer:
    """
    A basic character-level tokenizer.
    
    Every unique character in the training text becomes a token.
    Simple but produces very long sequences.
    
    Good for: tiny models, educational purposes
    Bad for:  real applications (sequences too long)
    """
    
    def __init__(self):
        # Mappings between characters and integer IDs
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0
    
    def train(self, text: str) -> None:
        """
        Build vocabulary from text — just collect unique characters.
        Sort them for deterministic behavior.
        """
        unique_chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(unique_chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(unique_chars)}
        self.vocab_size = len(unique_chars)
        print(f"Trained on {len(text):,} characters")
        print(f"Vocabulary size: {self.vocab_size}")
    
    def encode(self, text: str) -> List[int]:
        """Convert text to list of integer IDs."""
        # Unknown characters get mapped to a default (or raise error)
        return [self.char_to_id.get(ch, 0) for ch in text]
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert list of integer IDs back to text."""
        return ''.join(self.id_to_char.get(i, '') for i in token_ids)
    
    def save(self, path: str) -> None:
        """Save tokenizer vocabulary to disk."""
        with open(path, 'wb') as f:
            pickle.dump({'char_to_id': self.char_to_id}, f)
    
    @classmethod
    def load(cls, path: str) -> "CharacterTokenizer":
        """Load tokenizer from disk."""
        tok = cls()
        with open(path, 'rb') as f:
            data = pickle.load(f)
        tok.char_to_id = data['char_to_id']
        tok.id_to_char = {v: k for k, v in tok.char_to_id.items()}
        tok.vocab_size = len(tok.char_to_id)
        return tok


# ============================================================
# Video 07: Simple Word-Level Tokenizer (from scratch)
# ============================================================

class WordTokenizer:
    """
    A basic word-level tokenizer.
    
    Splits on whitespace and punctuation. More intuitive than
    character-level but has the OOV (out-of-vocabulary) problem.
    
    Good for: understanding tokenization concepts
    Bad for:  production (vocabulary too large, can't handle new words)
    """
    
    def __init__(self, max_vocab_size: int = 10000):
        self.max_vocab_size = max_vocab_size
        self.word_to_id = {'<UNK>': 0, '<PAD>': 1}  # Special tokens
        self.id_to_word = {0: '<UNK>', 1: '<PAD>'}
        self.vocab_size = 2
    
    def _pre_tokenize(self, text: str) -> List[str]:
        """Split text into words and punctuation tokens."""
        # Split on whitespace, keep punctuation as separate tokens
        tokens = re.findall(r'\w+|[^\w\s]', text)
        return [t.lower() for t in tokens]  # Lowercase for consistency
    
    def train(self, text: str) -> None:
        """Build vocabulary from most frequent words."""
        words = self._pre_tokenize(text)
        
        # Count frequencies
        from collections import Counter
        freq = Counter(words)
        
        # Take most common words up to max_vocab_size
        most_common = freq.most_common(self.max_vocab_size - self.vocab_size)
        
        for word, count in most_common:
            if word not in self.word_to_id:
                idx = len(self.word_to_id)
                self.word_to_id[word] = idx
                self.id_to_word[idx] = word
        
        self.vocab_size = len(self.word_to_id)
        print(f"Vocabulary size: {self.vocab_size:,}")
        print(f"Most common: {most_common[:5]}")
    
    def encode(self, text: str) -> List[int]:
        """Convert text to token IDs (unknown words become <UNK>)."""
        words = self._pre_tokenize(text)
        return [self.word_to_id.get(w, 0) for w in words]  # 0 = <UNK>
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text."""
        words = [self.id_to_word.get(i, '<UNK>') for i in token_ids]
        return ' '.join(words)


# ============================================================
# Video 08: Byte Pair Encoding (BPE) — Basic Implementation
# ============================================================

class BasicBPETokenizer:
    """
    A simplified BPE tokenizer implementation.
    
    BPE starts with characters and iteratively merges the most
    frequent adjacent pairs. This is the algorithm behind GPT.
    
    This is a teaching implementation — for production, use tiktoken
    or the HuggingFace tokenizers library.
    """
    
    def __init__(self, vocab_size: int = 1000):
        self.target_vocab_size = vocab_size
        self.merges = []           # List of (pair, new_token) merges
        self.vocab = set()         # Final vocabulary
        self.token_to_id = {}
        self.id_to_token = {}
    
    def _get_word_tokens(self, word: str) -> List[str]:
        """Split a word into characters with end-of-word marker."""
        return list(word) + ['</w>']
    
    def _get_stats(self, tokenized_words: List[List[str]]) -> dict:
        """Count frequency of all adjacent pairs."""
        from collections import Counter
        pairs = Counter()
        for word_tokens in tokenized_words:
            for i in range(len(word_tokens) - 1):
                pairs[(word_tokens[i], word_tokens[i+1])] += 1
        return pairs
    
    def _merge_vocab(self, pair: Tuple[str, str], tokenized_words: List[List[str]]) -> List[List[str]]:
        """Apply a merge rule to all tokenized words."""
        new_token = pair[0] + pair[1]
        new_words = []
        for word_tokens in tokenized_words:
            new_word = []
            i = 0
            while i < len(word_tokens):
                # Check if we can apply the merge at this position
                if i < len(word_tokens) - 1 and (word_tokens[i], word_tokens[i+1]) == pair:
                    new_word.append(new_token)
                    i += 2  # Skip the merged pair
                else:
                    new_word.append(word_tokens[i])
                    i += 1
            new_words.append(new_word)
        return new_words
    
    def train(self, text: str) -> None:
        """
        Train BPE on the given text.
        
        1. Split text into words
        2. Initialize each word as list of characters
        3. Iteratively merge most frequent adjacent pair
        4. Continue until target vocabulary size reached
        """
        # Pre-tokenize: split on whitespace
        words = text.split()
        
        # Initialize: each word = list of characters + </w>
        tokenized_words = [self._get_word_tokens(w) for w in words]
        
        # Build initial character vocabulary
        all_chars = set()
        for word_tokens in tokenized_words:
            for token in word_tokens:
                all_chars.add(token)
        
        print(f"Initial vocab size (characters): {len(all_chars)}")
        
        # Iteratively merge
        num_merges = self.target_vocab_size - len(all_chars)
        for i in range(num_merges):
            stats = self._get_stats(tokenized_words)
            if not stats:
                break
            
            # Find most frequent pair
            best_pair = max(stats, key=stats.get)
            tokenized_words = self._merge_vocab(best_pair, tokenized_words)
            self.merges.append(best_pair)
            
            if (i + 1) % 100 == 0:
                print(f"Merge {i+1}/{num_merges}: {best_pair[0]!r} + {best_pair[1]!r}")
        
        # Build final vocabulary
        self.vocab = all_chars.copy()
        for pair in self.merges:
            self.vocab.add(pair[0] + pair[1])
        
        # Create ID mappings
        sorted_vocab = sorted(self.vocab)
        self.token_to_id = {tok: i for i, tok in enumerate(sorted_vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(sorted_vocab)}
        
        print(f"\nFinal vocabulary size: {len(self.vocab)}")
    
    def encode(self, text: str) -> List[int]:
        """Encode text using learned BPE merges (greedy)."""
        words = text.split()
        all_tokens = []
        
        for word in words:
            # Start with characters
            tokens = self._get_word_tokens(word)
            
            # Apply merges greedily (in order they were learned)
            for pair in self.merges:
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                        new_tokens.append(pair[0] + pair[1])
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens
            
            # Convert to IDs
            for t in tokens:
                all_tokens.append(self.token_to_id.get(t, 0))
        
        return all_tokens
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        tokens = [self.id_to_token.get(i, '') for i in token_ids]
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')  # Restore word boundaries
        return text.strip()


# ============================================================
# Video 08: Using tiktoken (Production BPE Tokenizer)
# ============================================================

class GPT2Tokenizer:
    """
    Wrapper around OpenAI's tiktoken library.
    
    This is what you should use in practice — it's fast,
    well-tested, and matches GPT-2's original tokenizer exactly.
    
    Vocabulary size: 50,257
    Encoding: cl100k_base (GPT-2), p50k_base, etc.
    """
    
    def __init__(self, encoding_name: str = "gpt2"):
        self.enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.enc.n_vocab
        self.eot_token = self.enc.eot_token  # End-of-text token
    
    def encode(self, text: str, allowed_special: set = None) -> List[int]:
        """Encode text to token IDs."""
        if allowed_special is None:
            allowed_special = set()
        return self.enc.encode(text, allowed_special=allowed_special)
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs to text."""
        return self.enc.decode(token_ids)
    
    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """Encode multiple texts efficiently."""
        return self.enc.encode_batch(texts)
    
    def tokenize_with_details(self, text: str) -> List[Tuple[int, str]]:
        """
        Encode and show each token with its ID and text representation.
        Useful for understanding how text is tokenized.
        """
        token_ids = self.encode(text)
        details = []
        for tid in token_ids:
            token_text = self.decode([tid])
            # Show raw bytes for visualization
            details.append((tid, repr(token_text)))
        return details


def demonstrate_tokenization():
    """Show how tiktoken handles various text patterns."""
    tokenizer = GPT2Tokenizer()
    
    examples = [
        "Hello world!",
        "ChatGPT is amazing.",
        "The price is $42.50",
        "Email me at test@example.com",
        "The equation is E=mc²",
        "1000",
        "10000",
        "100000",
        "😀 Emoji test!",
    ]
    
    print("=" * 60)
    print("Tokenization Examples")
    print("=" * 60)
    
    for text in examples:
        tokens = tokenizer.tokenize_with_details(text)
        token_ids = [t[0] for t in tokens]
        
        print(f"\nText: {text!r}")
        print(f"Token IDs: {token_ids}")
        print(f"Number of tokens: {len(tokens)}")
        print("Token breakdown:")
        for tid, ttext in tokens:
            print(f"  {tid:6d}: {ttext}")


# ============================================================
# Video 10: Token Embeddings
# ============================================================

class TokenEmbedding(nn.Module):
    """
    Converts token IDs to continuous vector representations.
    
    This is just a lookup table: each token ID maps to a
    learned vector of dimension d_model.
    
    GPT-2 shares this same matrix for input embedding AND
    output projection (saves ~25% of parameters).
    """
    
    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout)
        
        # GPT-2 uses a scaled embedding (helps with training stability)
        self.scale = d_model ** 0.5
    
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: [batch_size, seq_len] — integer token IDs
        
        Returns:
            [batch_size, seq_len, d_model] — embedded vectors
        """
        x = self.embedding(token_ids) * self.scale
        return self.dropout(x)
    
    @property
    def weight(self):
        """Access embedding weights (shared with output layer)."""
        return self.embedding.weight


# ============================================================
# Video 11: Positional Embeddings
# ============================================================

class PositionalEmbedding(nn.Module):
    """
    Adds position information to token embeddings.
    
    GPT-2 uses learned positional embeddings — each position
    (0 to max_seq_len-1) gets its own trainable vector.
    
    Without this, "dog bites man" and "man bites dog" would
    look identical to the transformer!
    """
    
    def __init__(self, max_seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.max_seq_len = max_seq_len
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model] — token embeddings
        
        Returns:
            x + position embeddings, same shape
        """
        seq_len = x.size(1)
        
        # Create position indices: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=x.device)
        # [seq_len, d_model] — broadcasted over batch dimension
        pos_emb = self.pos_embedding(positions)
        
        # Add positional info to token embeddings
        return self.dropout(x + pos_emb)


class SinusoidalPositionalEmbedding(nn.Module):
    """
    Fixed sinusoidal position encodings (original Transformer).
    
    Uses sine and cosine functions of different frequencies.
    Can extrapolate to sequences longer than seen during training.
    """
    
    def __init__(self, max_seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # Create position encodings
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(max_seq_len).unsqueeze(1).float()
        
        # Different frequencies for each dimension
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * 
            (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        
        # Even dimensions: sin, odd dimensions: cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter — fixed, not learned)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_seq_len, d_model]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        # Add fixed positional encodings
        return self.dropout(x + self.pe[:, :seq_len])


# ============================================================
# Video 09 & 12: Dataset and DataLoader
# ============================================================

class GPTDataset(Dataset):
    """
    Dataset for GPT-style next-token prediction training.
    
    Uses a sliding window to create (input, target) pairs:
    - Input: tokens[i : i+block_size]
    - Target: tokens[i+1 : i+block_size+1] (shifted by 1)
    
    Each window provides block_size training signals,
    making training very efficient.
    """
    
    def __init__(self, token_ids: Union[List[int], torch.Tensor], block_size: int):
        if not isinstance(token_ids, torch.Tensor):
            token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.data = token_ids
        self.block_size = block_size
    
    def __len__(self) -> int:
        # We need block_size+1 tokens per sample (input + target)
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            (input_ids, target_ids) — both of shape [block_size]
        """
        # Grab a chunk of block_size+1 tokens
        chunk = self.data[idx : idx + self.block_size + 1]
        
        # Input: first block_size tokens
        x = chunk[:-1]
        # Target: last block_size tokens (shifted by 1)
        y = chunk[1:]
        
        return x, y


class GPTDataLoader:
    """
    Factory for creating train/validation dataloaders.
    Encapsulates the complete data preparation pipeline.
    """
    
    @staticmethod
    def prepare(
        text: str,
        tokenizer,
        block_size: int = 256,
        batch_size: int = 8,
        train_ratio: float = 0.9,
        shuffle_train: bool = True,
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Complete pipeline: tokenize → split → create dataloaders.
        
        Args:
            text: Raw text to train on
            tokenizer: Any tokenizer with .encode() method
            block_size: Sequence length (context window)
            batch_size: Samples per batch
            train_ratio: Fraction for training (rest for validation)
        
        Returns:
            (train_dataloader, val_dataloader)
        """
        # 1. Tokenize
        token_ids = tokenizer.encode(text)
        print(f"Total tokens: {len(token_ids):,}")
        
        # 2. Train/validation split
        split_idx = int(len(token_ids) * train_ratio)
        train_ids = token_ids[:split_idx]
        val_ids = token_ids[split_idx:]
        
        print(f"Train tokens: {len(train_ids):,}")
        print(f"Val tokens:   {len(val_ids):,}")
        
        # 3. Create datasets
        train_dataset = GPTDataset(train_ids, block_size)
        val_dataset = GPTDataset(val_ids, block_size)
        
        # 4. Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=shuffle_train,
            drop_last=True,     # Avoid partial batches
            num_workers=0,      # Set >0 for parallel loading
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,      # No need to shuffle validation
            drop_last=True,
        )
        
        print(f"Train batches per epoch: {len(train_loader)}")
        print(f"Val batches per epoch:   {len(val_loader)}")
        
        return train_loader, val_loader
    
    @staticmethod
    def prepare_from_file(
        filepath: str,
        tokenizer,
        block_size: int = 256,
        batch_size: int = 8,
        train_ratio: float = 0.9,
    ) -> Tuple[DataLoader, DataLoader]:
        """Convenience method: load text from file, then prepare."""
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        return GPTDataLoader.prepare(text, tokenizer, block_size, batch_size, train_ratio)


# ============================================================
# Video 12: Complete Preprocessing Pipeline
# ============================================================

def full_preprocessing_pipeline(
    text: str,
    vocab_size: int = 50257,
    block_size: int = 256,
    batch_size: int = 8,
    d_model: int = 768,
    use_tiktoken: bool = True,
) -> dict:
    """
    The complete preprocessing pipeline in one function.
    
    Returns everything you need to start training:
      - Tokenizer (trained)
      - Train and validation dataloaders
      - Embedding layers (initialized)
      - Dataset info
    
    This is the "batteries included" version that ties everything
    from Videos 7-12 together.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Initialize tokenizer
    print("\n" + "=" * 50)
    print("Step 1: Initialize Tokenizer")
    print("=" * 50)
    
    if use_tiktoken:
        tokenizer = GPT2Tokenizer()
    else:
        # For small experiments, use basic BPE
        tokenizer = BasicBPETokenizer(vocab_size=min(vocab_size, 5000))
        print("Training BPE tokenizer...")
        tokenizer.train(text)
    
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    
    # 2. Create dataloaders
    print("\n" + "=" * 50)
    print("Step 2: Create DataLoaders")
    print("=" * 50)
    
    train_loader, val_loader = GPTDataLoader.prepare(
        text=text,
        tokenizer=tokenizer,
        block_size=block_size,
        batch_size=batch_size,
        train_ratio=0.9,
    )
    
    # 3. Initialize embedding layers
    print("\n" + "=" * 50)
    print("Step 3: Initialize Embeddings")
    print("=" * 50)
    
    token_embedding = TokenEmbedding(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
    ).to(device)
    
    pos_embedding = PositionalEmbedding(
        max_seq_len=block_size,
        d_model=d_model,
    ).to(device)
    
    # Count parameters
    emb_params = sum(p.numel() for p in token_embedding.parameters())
    pos_params = sum(p.numel() for p in pos_embedding.parameters())
    print(f"Token embedding params: {emb_params:,}")
    print(f"Position embedding params: {pos_params:,}")
    print(f"Total embedding params: {emb_params + pos_params:,}")
    
    # 4. Verify with a sample
    print("\n" + "=" * 50)
    print("Step 4: Verification")
    print("=" * 50)
    
    batch = next(iter(train_loader))
    inputs, targets = batch
    inputs = inputs.to(device)
    
    print(f"Sample batch shape: {inputs.shape}")  # [batch, block_size]
    print(f"Target shape:       {targets.shape}")
    
    # Pass through embeddings
    x = token_embedding(inputs)
    x = pos_embedding(x)
    print(f"After embeddings:   {x.shape}")  # [batch, block_size, d_model]
    
    return {
        'tokenizer': tokenizer,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'token_embedding': token_embedding,
        'pos_embedding': pos_embedding,
        'config': {
            'vocab_size': tokenizer.vocab_size,
            'block_size': block_size,
            'batch_size': batch_size,
            'd_model': d_model,
        }
    }


# ============================================================
# Utility: Save and Load Preprocessed Data
# ============================================================

def save_preprocessed(token_ids: List[int], filepath: str) -> None:
    """Save tokenized data to avoid re-tokenizing."""
    torch.save(torch.tensor(token_ids, dtype=torch.long), filepath)
    print(f"Saved tokenized data to {filepath}")


def load_preprocessed(filepath: str) -> torch.Tensor:
    """Load pre-tokenized data."""
    return torch.load(filepath)


# ============================================================
# Demo: Putting it all together
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Chapter 2: Tokenization and Data Preprocessing")
    print("=" * 70)
    
    # 1. Demonstrate tiktoken
    print("\n" + "=" * 70)
    print("DEMONSTRATION: tiktoken (GPT-2 BPE Tokenizer)")
    print("=" * 70)
    demonstrate_tokenization()
    
    # 2. Test with sample text
    print("\n" + "=" * 70)
    print("TEST: Full Preprocessing Pipeline")
    print("=" * 70)
    
    sample_text = """
    The quick brown fox jumps over the lazy dog. This is a common
    pangram used to test typewriters and keyboards. It contains every
    letter of the English alphabet at least once.
    
    Large language models learn to predict the next token in a sequence.
    They are trained on vast amounts of text data from the internet,
    books, and other sources. The transformer architecture, introduced
    in 2017, revolutionized natural language processing.
    """ * 50  # Repeat for meaningful dataset size
    
    result = full_preprocessing_pipeline(
        text=sample_text,
        block_size=64,    # Small for demo
        batch_size=4,     # Small for demo
        d_model=256,      # Small for demo
    )
    
    print("\n" + "=" * 70)
    print("Pipeline Summary:")
    print(f"  Tokenizer vocab size: {result['config']['vocab_size']:,}")
    print(f"  Block size:           {result['config']['block_size']}")
    print(f"  Batch size:           {result['config']['batch_size']}")
    print(f"  d_model:              {result['config']['d_model']}")
    print(f"  Train batches:        {len(result['train_loader'])}")
    print(f"  Val batches:          {len(result['val_loader'])}")
    print("\n✓ Preprocessing pipeline complete — ready for model training!")
