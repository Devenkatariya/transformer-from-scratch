"""
Transformer Encoder — stack of N identical layers.

Each encoder layer:
    1. Multi-Head Self-Attention (with residual + LayerNorm)
    2. Position-wise Feed-Forward Network (with residual + LayerNorm)

Pre-LN vs Post-LN:
    Original paper uses Post-LN: x = LayerNorm(x + Sublayer(x))
    Modern practice prefers Pre-LN: x = x + Sublayer(LayerNorm(x))
    Pre-LN is more stable to train — we implement Pre-LN here.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from .attention import MultiHeadAttention


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.
    FFN(x) = max(0, xW_1 + b_1)W_2 + b_2
    d_ff is typically 4 * d_model (2048 for d_model=512 in the paper).
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),             # GELU outperforms ReLU in practice
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self._init_weights()

    def _init_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Single encoder layer: Self-Attention + FFN with Pre-LN and residuals."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn       = FeedForward(d_model, d_ff, dropout)
        self.norm1     = nn.LayerNorm(d_model)
        self.norm2     = nn.LayerNorm(d_model)
        self.dropout   = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN Self-Attention with residual
        normed = self.norm1(x)
        attn_out, attn_weights = self.self_attn(normed, normed, normed, src_mask)
        x = x + self.dropout(attn_out)

        # Pre-LN FFN with residual
        x = x + self.ffn(self.norm2(x))

        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Stack of N EncoderLayers."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        attn_weights = []
        for layer in self.layers:
            x, weights = layer(x, src_mask)
            attn_weights.append(weights)
        return self.norm(x), attn_weights
