"""
Multi-Head Self-Attention — implemented from scratch in pure PyTorch.

Mathematical foundation:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

Multi-head version:
    head_i = Attention(Q * W_i^Q, K * W_i^K, V * W_i^V)
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W^O

Why divide by sqrt(d_k)?
    The dot product Q*K^T grows with d_k. Large values push softmax
    into regions with near-zero gradients (vanishing gradients during
    training). Scaling by 1/sqrt(d_k) keeps the variance stable.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class ScaledDotProductAttention(nn.Module):
    """
    Core attention operation.
    Input shapes:
        Q, K, V: (batch, heads, seq_len, d_k)
        mask:    (batch, 1, 1, seq_len) or (batch, 1, seq_len, seq_len)
    Output:
        attended: (batch, heads, seq_len, d_k)
        weights:  (batch, heads, seq_len, seq_len)  [for visualization]
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d_k = Q.size(-1)

        # Scaled dot-product: (batch, heads, seq_q, seq_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # Apply mask — set masked positions to -inf so softmax gives ~0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over key dimension
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # Weighted sum of values
        attended = torch.matmul(weights, V)
        return attended, weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention as described in 'Attention Is All You Need' (Vaswani et al., 2017).

    Splits d_model into h heads, each attending independently,
    then concatenates and projects back to d_model.

    This allows the model to jointly attend to information from
    different representation subspaces at different positions.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model  = d_model
        self.n_heads  = n_heads
        self.d_k      = d_model // n_heads   # dimension per head

        # Linear projections for Q, K, V and output
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attention = ScaledDotProductAttention(dropout)
        self.dropout   = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        """Xavier uniform initialization — maintains variance across layers."""
        for layer in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(layer.weight)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Reshape (batch, seq, d_model) → (batch, heads, seq, d_k)
        This allows each head to attend independently in parallel.
        """
        batch, seq, _ = x.shape
        x = x.view(batch, seq, self.n_heads, self.d_k)
        return x.transpose(1, 2)   # (batch, heads, seq, d_k)

    def merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse split_heads: (batch, heads, seq, d_k) → (batch, seq, d_model)"""
        batch, heads, seq, d_k = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Project and split into heads
        Q = self.split_heads(self.W_q(query))
        K = self.split_heads(self.W_k(key))
        V = self.split_heads(self.W_v(value))

        # Attention per head (in parallel)
        attended, weights = self.attention(Q, K, V, mask)

        # Merge heads and project output
        merged = self.merge_heads(attended)
        output = self.W_o(merged)

        return output, weights
