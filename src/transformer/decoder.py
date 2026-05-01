"""
Transformer Decoder — stack of N decoder layers.

Each decoder layer has THREE sublayers:
    1. Masked Multi-Head Self-Attention (causal mask prevents attending to future)
    2. Cross-Attention over encoder output
    3. Feed-Forward Network

The causal mask is critical for autoregressive generation — at position i,
the decoder can only see positions 0..i, not i+1..T.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from .attention import MultiHeadAttention
from .encoder import FeedForward


class DecoderLayer(nn.Module):
    """Single decoder layer with masked self-attention + cross-attention + FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn  = MultiHeadAttention(d_model, n_heads, dropout)   # masked
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)   # over encoder
        self.ffn        = FeedForward(d_model, d_ff, dropout)
        self.norm1      = nn.LayerNorm(d_model)
        self.norm2      = nn.LayerNorm(d_model)
        self.norm3      = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Masked self-attention (causal — can only see past tokens)
        normed = self.norm1(x)
        self_attn_out, self_weights = self.self_attn(normed, normed, normed, tgt_mask)
        x = x + self.dropout(self_attn_out)

        # Cross-attention over encoder output
        normed = self.norm2(x)
        cross_attn_out, cross_weights = self.cross_attn(normed, enc_output, enc_output, src_mask)
        x = x + self.dropout(cross_attn_out)

        # FFN
        x = x + self.ffn(self.norm3(x))

        return x, self_weights, cross_weights


class TransformerDecoder(nn.Module):
    """Stack of N DecoderLayers."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list, list]:
        self_weights_all  = []
        cross_weights_all = []

        for layer in self.layers:
            x, sw, cw = layer(x, enc_output, tgt_mask, src_mask)
            self_weights_all.append(sw)
            cross_weights_all.append(cw)

        return self.norm(x), self_weights_all, cross_weights_all


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal (lower-triangular) mask.
    Position i can attend to positions 0..i only.
    Shape: (1, 1, seq_len, seq_len)
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def make_padding_mask(seq: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """
    Create a padding mask — 1 where token is real, 0 where padded.
    Shape: (batch, 1, 1, seq_len)
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)
