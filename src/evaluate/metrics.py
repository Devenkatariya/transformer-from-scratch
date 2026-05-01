"""Evaluation metrics — accuracy, perplexity, BLEU."""
import math, torch
import numpy as np
from typing import List

def compute_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    return (preds.argmax(-1) == labels).float().mean().item()

def compute_perplexity(loss: float) -> float:
    return math.exp(loss)

def compute_bleu(hypotheses: List[str], references: List[str]) -> float:
    try:
        import sacrebleu
        result = sacrebleu.corpus_bleu(hypotheses, [references])
        return result.score
    except Exception:
        return 0.0
