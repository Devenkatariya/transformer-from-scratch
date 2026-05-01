"""Tests for full transformer models."""
import torch
import pytest
from src.transformer import (
    TransformerEncoderModel, TransformerDecoderModel,
    TransformerSeq2Seq, get_model_summary,
    make_causal_mask, make_padding_mask,
)


def test_encoder_model_output_shape():
    model = TransformerEncoderModel(vocab_size=1000, d_model=64, n_heads=4,
                                    n_layers=2, d_ff=256, num_classes=3)
    x      = torch.randint(0, 1000, (2, 20))
    logits, attn = model(x)
    assert logits.shape == (2, 3)
    assert len(attn) == 2   # 2 layers


def test_decoder_lm_output_shape():
    model = TransformerDecoderModel(vocab_size=500, d_model=64, n_heads=4,
                                    n_layers=2, d_ff=256, max_seq_len=50)
    x      = torch.randint(0, 500, (2, 30))
    logits = model(x)
    assert logits.shape == (2, 30, 500)


def test_seq2seq_output_shape():
    model = TransformerSeq2Seq(src_vocab_size=500, tgt_vocab_size=600,
                                d_model=64, n_heads=4, n_encoder_layers=2,
                                n_decoder_layers=2, d_ff=256, max_seq_len=50)
    src    = torch.randint(0, 500, (2, 15))
    tgt    = torch.randint(0, 600, (2, 12))
    logits = model(src, tgt)
    assert logits.shape == (2, 12, 600)


def test_causal_mask_shape():
    mask = make_causal_mask(10, torch.device("cpu"))
    assert mask.shape == (1, 1, 10, 10)
    # Lower triangular
    assert mask[0, 0, 0, 1].item() == 0
    assert mask[0, 0, 1, 0].item() == 1


def test_model_summary():
    model   = TransformerEncoderModel(vocab_size=100, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    summary = get_model_summary(model)
    assert "total_params_M" in summary
    assert summary["total_params_M"] > 0


def test_lm_generate():
    model  = TransformerDecoderModel(vocab_size=100, d_model=32, n_heads=4,
                                      n_layers=2, d_ff=128, max_seq_len=50)
    prompt = torch.randint(0, 100, (1, 5))
    gen    = model.generate(prompt, max_new_tokens=10)
    assert gen.shape == (1, 15)   # 5 prompt + 10 generated
