"""Tests for LoRA implementation."""
import torch
import torch.nn as nn
import pytest
from src.finetune.lora import LoRALayer, get_lora_param_count


def test_lora_layer_output_shape():
    linear = nn.Linear(64, 32)
    lora   = LoRALayer(linear, r=4, alpha=8, dropout=0.0)
    x      = torch.randn(2, 10, 64)
    out    = lora(x)
    assert out.shape == (2, 10, 32)


def test_lora_original_frozen():
    linear = nn.Linear(64, 32)
    lora   = LoRALayer(linear, r=4, alpha=8)
    for p in lora.original.parameters():
        assert not p.requires_grad


def test_lora_adapters_trainable():
    linear = nn.Linear(64, 32)
    lora   = LoRALayer(linear, r=4, alpha=8)
    assert lora.lora_A.weight.requires_grad
    assert lora.lora_B.weight.requires_grad


def test_lora_b_initialized_zero():
    """B initialized to zero means ΔW = B*A = 0 at start (model unchanged)."""
    linear = nn.Linear(64, 32)
    lora   = LoRALayer(linear, r=4, alpha=8, dropout=0.0)
    assert torch.allclose(lora.lora_B.weight, torch.zeros_like(lora.lora_B.weight))


def test_lora_param_count():
    model = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    # Freeze all
    for p in model.parameters():
        p.requires_grad = False
    # Add one trainable param
    model[0] = LoRALayer(model[0], r=8, alpha=16)
    counts = get_lora_param_count(model)
    assert counts["trainable_params_M"] > 0
    assert counts["trainable_pct"] < 100
