"""Attention weight visualization and training curve plots."""
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_attention_weights(
    attention_weights: torch.Tensor,
    tokens: List[str] = None,
    layer: int = 0,
    head: int = 0,
    save_path: str = "results/attention_map.png",
):
    """Visualize attention weights as a heatmap."""
    attn = attention_weights[layer][0, head].detach().cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(attn, cmap="Blues", ax=ax, square=True,
                xticklabels=tokens or [], yticklabels=tokens or [],
                cbar_kws={"label": "Attention Weight"})
    ax.set_title(f"Attention Weights — Layer {layer+1}, Head {head+1}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Attention map saved: {save_path}")


def plot_training_curves(history: dict, save_path: str = "results/training_curves.png"):
    """Plot loss/accuracy/perplexity training curves."""
    fig, axes = plt.subplots(1, len(history), figsize=(6 * len(history), 4))
    if len(history) == 1:
        axes = [axes]
    for ax, (metric, values) in zip(axes, history.items()):
        ax.plot(values, color="#4C72B0", linewidth=2)
        ax.set_title(metric, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Training curves saved: {save_path}")

from typing import List
