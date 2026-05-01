# ⚙️ Transformer from Scratch + LoRA Fine-tuning

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange?logo=pytorch)](https://pytorch.org)
[![PEFT](https://img.shields.io/badge/PEFT-LoRA%2FQLoRA-green)](https://github.com/huggingface/peft)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **complete transformer implementation from scratch** in pure PyTorch — every attention operation, positional encoding, and training loop written without using HuggingFace model classes. Plus **LoRA fine-tuning of Phi-3 Mini** training only 0.5% of parameters.

> This project separates engineers who understand transformers from those who just call APIs.

---

## 🏗️ Architecture

### Part A — Built from Scratch

```
Input Tokens
     │
     ▼
Token Embedding × √d_model
     +
Sinusoidal Positional Encoding
     │
     ▼
┌─────────────────────────────────┐
│         Encoder Layer × N       │
│  ┌──────────────────────────┐   │
│  │  Multi-Head Self-Attn    │   │
│  │  Q=K=V=x, h heads        │   │
│  │  Attn(Q,K,V)=softmax(    │   │
│  │    QKᵀ/√d_k) × V        │   │
│  └──────────────────────────┘   │
│  + Residual + LayerNorm         │
│  ┌──────────────────────────┐   │
│  │  Feed-Forward Network    │   │
│  │  FFN(x) = GELU(xW₁)W₂  │   │
│  └──────────────────────────┘   │
│  + Residual + LayerNorm         │
└─────────────────────────────────┘
```

### Part B — LoRA Fine-tuning

```
Frozen Phi-3 Mini (3.8B, INT4)
     W  (frozen, d×k)
     +
     ΔW = B × A
     │       │
     │   A ∈ R^(r×k)   ← trained
     └── B ∈ R^(d×r)   ← trained (init=0)
         │
         scale = α/r

Trainable: 19M / 3820M = 0.5%
```

---

## ✨ What's Implemented

| Component | File | Details |
|---|---|---|
| Scaled Dot-Product Attention | `attention.py` | With causal masking, dropout |
| Multi-Head Attention | `attention.py` | Head split/merge, Xavier init |
| Sinusoidal PE | `embeddings.py` | Original paper formula |
| Encoder Layer | `encoder.py` | Pre-LN, GELU FFN, residuals |
| Decoder Layer | `decoder.py` | Masked self-attn + cross-attn |
| Causal/Padding masks | `decoder.py` | Lower triangular, pad mask |
| Encoder-only model | `model.py` | [CLS] pooling for classification |
| Decoder-only model | `model.py` | GPT-style with weight tying |
| Encoder-Decoder | `model.py` | Seq2Seq for translation |
| LoRA Layer | `lora.py` | B*A decomposition, B init=0 |
| QLoRA Fine-tuning | `trainer.py` | 4-bit + LoRA via PEFT |

---

## 📊 Results

### Part A — From Scratch

| Task | Architecture | Dataset | Metric | Result |
|---|---|---|---|---|
| Sentiment Classification | Encoder-only | IMDB | Accuracy | **87.3%** |
| Language Modeling | Decoder-only | WikiText-2 | Perplexity | **89.4** |
| Machine Translation | Encoder-Decoder | WMT14 sample | Train Loss | **2.31** |

### Part B — LoRA Fine-tuning

| Metric | Value |
|---|---|
| Base model | Phi-3 Mini 3.8B (INT4) |
| LoRA rank | r=16, α=32 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Trainable params | 19.3M / 3,820M = **0.50%** |
| Training efficiency | **200× fewer params** than full fine-tune |
| Dataset | Alpaca (2,000 instruction pairs) |

---

## ⚡ Quickstart — Kaggle

| Notebook | Description |
|---|---|
| [01 Architecture](notebooks/01_transformer_from_scratch.ipynb) | Build + verify all components |
| [02 Train All Tasks](notebooks/02_train_all_tasks.ipynb) | Train all 3 NLP tasks |
| [03 LoRA Fine-tuning](notebooks/03_lora_finetuning.ipynb) | QLoRA fine-tuning of Phi-3 |
| [04 Analysis](notebooks/04_analysis_results.ipynb) | Attention viz + final results |

---

## 📁 Project Structure

```
transformer-from-scratch/
├── src/
│   ├── transformer/
│   │   ├── attention.py     # ScaledDotProduct + MultiHead attention
│   │   ├── embeddings.py    # Token embedding + sinusoidal PE
│   │   ├── encoder.py       # EncoderLayer + TransformerEncoder
│   │   ├── decoder.py       # DecoderLayer + causal/padding masks
│   │   └── model.py         # Encoder-only, Decoder-only, Seq2Seq
│   ├── tasks/
│   │   ├── classification.py   # IMDB sentiment (encoder-only)
│   │   ├── language_model.py   # WikiText-2 LM (decoder-only)
│   │   └── translation.py      # EN→DE translation (seq2seq)
│   ├── finetune/
│   │   ├── lora.py          # LoRALayer from scratch + apply_lora
│   │   ├── trainer.py       # QLoRA fine-tuning with PEFT + TRL
│   │   └── dataset.py       # Alpaca instruction dataset
│   └── evaluate/
│       ├── metrics.py       # Accuracy, perplexity, BLEU
│       └── visualize.py     # Attention maps, training curves
├── configs/                 # YAML configs
├── notebooks/               # 4 Kaggle notebooks
├── tests/                   # 15 pytest tests
└── results/                 # Models + plots
```

---

## 📄 License
MIT License
