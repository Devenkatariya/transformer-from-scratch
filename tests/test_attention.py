"""Tests for attention mechanism."""
import torch
import pytest
from src.transformer.attention import ScaledDotProductAttention, MultiHeadAttention


def test_scaled_dot_product_shapes():
    attn   = ScaledDotProductAttention(dropout=0.0)
    B, H, T, d_k = 2, 4, 10, 32
    Q = torch.randn(B, H, T, d_k)
    K = torch.randn(B, H, T, d_k)
    V = torch.randn(B, H, T, d_k)
    out, weights = attn(Q, K, V)
    assert out.shape     == (B, H, T, d_k)
    assert weights.shape == (B, H, T, T)


def test_attention_weights_sum_to_one():
    attn = ScaledDotProductAttention(dropout=0.0)
    Q = K = V = torch.randn(1, 1, 5, 16)
    _, weights = attn(Q, K, V)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_causal_mask_blocks_future():
    """With causal mask, position i should not attend to j > i."""
    attn = ScaledDotProductAttention(dropout=0.0)
    T   = 5
    mask = torch.tril(torch.ones(T, T)).unsqueeze(0).unsqueeze(0)
    Q = K = V = torch.randn(1, 1, T, 16)
    _, weights = attn(Q, K, V, mask)
    # Upper triangle (future tokens) should have ~0 attention
    for i in range(T):
        for j in range(i + 1, T):
            assert weights[0, 0, i, j].item() < 1e-5, f"Position ({i},{j}) should be masked"


def test_multihead_attention_output_shape():
    d_model, n_heads, seq_len, batch = 128, 4, 20, 2
    mha = MultiHeadAttention(d_model, n_heads, dropout=0.0)
    x   = torch.randn(batch, seq_len, d_model)
    out, weights = mha(x, x, x)
    assert out.shape     == (batch, seq_len, d_model)
    assert weights.shape == (batch, n_heads, seq_len, seq_len)


def test_multihead_attention_different_qkv():
    """Cross-attention: Q from one source, K/V from another."""
    d_model = 64
    mha     = MultiHeadAttention(d_model, 4, dropout=0.0)
    q = torch.randn(2, 10, d_model)   # decoder queries
    k = torch.randn(2, 15, d_model)   # encoder keys
    v = torch.randn(2, 15, d_model)   # encoder values
    out, _ = mha(q, k, v)
    assert out.shape == (2, 10, d_model)
