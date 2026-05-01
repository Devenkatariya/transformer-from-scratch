"""
Embeddings + Positional Encoding.

Why positional encoding?
    Self-attention is permutation-invariant — it treats the sequence
    as a set, not an ordered list. Without positional encoding,
    "dog bites man" and "man bites dog" would produce identical
    representations. Positional encoding injects position information.

Sinusoidal encoding (original paper):
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

Why sinusoidal vs learned?
    - Generalize to sequences longer than training length
    - No additional parameters
    - Relative positions can be represented as linear functions
"""

import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Standard token embedding with sqrt(d_model) scaling (from paper)."""

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.d_model   = d_model
        nn.init.xavier_uniform_(self.embedding.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Scale by sqrt(d_model) so embeddings don't get overwhelmed by PE
        return self.embedding(x) * math.sqrt(self.d_model)


class SinusoidalPositionalEncoding(nn.Module):
    """
    Fixed sinusoidal positional encoding — not learned.
    Registered as a buffer (not a parameter) so it moves with the model
    to GPU but is not updated during backprop.
    """

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build PE matrix: shape (max_seq_len, d_model)
        pe  = torch.zeros(max_seq_len, d_model)
        pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)

        # Division term: 10000^(2i/d_model) in log space for numerical stability
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div_term)   # even indices
        pe[:, 1::2] = torch.cos(pos * div_term)   # odd indices

        # Add batch dimension and register as buffer
        pe = pe.unsqueeze(0)   # (1, max_seq_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEmbedding(nn.Module):
    """Combines token embedding + positional encoding."""

    def __init__(self, vocab_size: int, d_model: int, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.token_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_enc   = SinusoidalPositionalEncoding(d_model, max_seq_len, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos_enc(self.token_emb(x))
