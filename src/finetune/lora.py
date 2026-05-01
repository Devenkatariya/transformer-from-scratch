"""
LoRA — Low-Rank Adaptation of Large Language Models.
(Hu et al., 2021 — https://arxiv.org/abs/2106.09685)

Core idea:
    A pre-trained weight matrix W ∈ R^(d×k) is frozen.
    Instead of updating W directly, we add a low-rank decomposition:
        W' = W + ΔW = W + B * A
    where A ∈ R^(r×k), B ∈ R^(d×r), and r << min(d, k).

    This reduces trainable parameters from d*k to r*(d+k).
    For Phi-3 Mini's attention layers:
        d = k = 3072 (hidden size)
        Full fine-tune: 3072 * 3072 = 9.4M params per layer
        LoRA (r=16):    16 * (3072 + 3072) = 98K params per layer
        Reduction: 96x fewer parameters per layer

    The scaling factor α/r controls the magnitude of updates.
    Common practice: set alpha = 2*r (so scale = 2.0).
"""

import torch
import torch.nn as nn
import math
from src.utils import get_logger

logger = get_logger(__name__)


class LoRALayer(nn.Module):
    """
    A single LoRA adapter that wraps an existing nn.Linear layer.
    The original weights are frozen; only A and B are trained.
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        r: int = 16,
        alpha: float = 32,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.original = original_layer
        self.r        = r
        self.scale    = alpha / r   # LoRA scaling factor

        in_features  = original_layer.in_features
        out_features = original_layer.out_features

        # LoRA matrices A and B
        # A: initialized with Kaiming uniform (standard)
        # B: initialized with zeros (so ΔW = B*A = 0 at start → same as original model)
        self.lora_A = nn.Linear(in_features,  r,            bias=False)
        self.lora_B = nn.Linear(r,            out_features, bias=False)
        self.dropout = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        # Freeze original weights
        for param in self.original.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original frozen forward + LoRA adaptation
        original_out = self.original(x)
        lora_out     = self.lora_B(self.lora_A(self.dropout(x))) * self.scale
        return original_out + lora_out


def apply_lora_to_model(
    model: nn.Module,
    target_modules: list,
    r: int = 16,
    alpha: float = 32,
    dropout: float = 0.05,
) -> nn.Module:
    """
    Replace target linear layers with LoRA-wrapped versions.
    All other parameters remain frozen.
    """
    replaced = 0
    for name, module in model.named_modules():
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                parent_name, attr_name = name.rsplit(".", 1)
                parent = dict(model.named_modules())[parent_name]
                lora_layer = LoRALayer(module, r=r, alpha=alpha, dropout=dropout)
                setattr(parent, attr_name, lora_layer)
                replaced += 1

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct       = trainable / total * 100

    logger.info(f"LoRA applied to {replaced} layers")
    logger.info(f"Total params:     {total/1e6:.2f}M")
    logger.info(f"Trainable params: {trainable/1e6:.3f}M ({pct:.3f}%)")
    logger.info(f"Reduction factor: {total/trainable:.1f}x fewer params than full fine-tune")

    return model


def get_lora_param_count(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params_M":     round(total / 1e6, 3),
        "trainable_params_M": round(trainable / 1e6, 4),
        "trainable_pct":      round(trainable / total * 100, 4),
        "reduction_factor":   round(total / trainable, 1) if trainable > 0 else 0,
    }
