"""
Task 2 — Causal Language Modeling on WikiText-2.
Trains a GPT-style decoder-only transformer.
Evaluates with perplexity: PPL = exp(cross_entropy_loss)
"""

import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import mlflow
from src.transformer import TransformerDecoderModel, get_model_summary
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)


class WikiTextDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, seq_len: int = 128):
        self.tokens  = tokens
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx):
        start  = idx * self.seq_len
        inputs = self.tokens[start:start + self.seq_len]
        labels = self.tokens[start + 1:start + self.seq_len + 1]
        return inputs, labels


def load_wikitext(vocab_size: int = 10000, seq_len: int = 128):
    from datasets import load_dataset
    from collections import Counter

    dataset   = load_dataset("wikitext", "wikitext-2-raw-v1")
    all_text  = " ".join(dataset["train"]["text"])
    test_text = " ".join(dataset["test"]["text"])

    # Build vocab
    words   = all_text.split()
    counter = Counter(words)
    vocab   = {"<PAD>": 0, "<UNK>": 1, "<EOS>": 2}
    for w, _ in counter.most_common(vocab_size - 3):
        vocab[w] = len(vocab)

    def tokenize(text):
        return torch.tensor([vocab.get(w, 1) for w in text.split()], dtype=torch.long)

    train_tokens = tokenize(all_text)
    test_tokens  = tokenize(test_text)

    train_ds = WikiTextDataset(train_tokens, seq_len)
    test_ds  = WikiTextDataset(test_tokens,  seq_len)
    return train_ds, test_ds, vocab


def train_language_model(
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    seq_len: int = 128,
) -> dict:
    logger.info("=== Task 2: Causal Language Modeling (WikiText-2) ===")

    train_ds, test_ds, vocab = load_wikitext(seq_len=seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    model     = TransformerDecoderModel(
        vocab_size=len(vocab), d_model=d_model,
        n_heads=n_heads, n_layers=n_layers,
        d_ff=d_model * 4, max_seq_len=seq_len + 1,
    ).to(DEVICE)
    summary   = get_model_summary(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)   # ignore PAD
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mlflow.set_experiment("transformer-language-model")
    with mlflow.start_run(run_name="wikitext2-decoder-lm"):
        mlflow.log_params({"d_model": d_model, "n_heads": n_heads,
                           "n_layers": n_layers, "lr": lr, "epochs": epochs})

        best_ppl = float("inf")
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss, total_tokens = 0.0, 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                logits = model(inputs)                              # (B, T, V)
                loss   = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss   += loss.item() * labels.numel()
                total_tokens += labels.numel()

            # Eval perplexity
            model.eval()
            eval_loss, eval_tokens = 0.0, 0
            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                    logits   = model(inputs)
                    loss     = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                    eval_loss   += loss.item() * labels.numel()
                    eval_tokens += labels.numel()

            scheduler.step()
            train_ppl = math.exp(total_loss / total_tokens)
            eval_ppl  = math.exp(eval_loss  / eval_tokens)
            best_ppl  = min(best_ppl, eval_ppl)

            mlflow.log_metrics({"train_ppl": train_ppl, "eval_ppl": eval_ppl}, step=epoch)
            logger.info(f"Epoch {epoch:3d}/{epochs} | Train PPL: {train_ppl:.2f} | Eval PPL: {eval_ppl:.2f}")

        mlflow.log_metric("best_eval_ppl", best_ppl)
        torch.save(model.state_dict(), "results/lm_model.pth")
        logger.info(f"LM done. Best eval perplexity: {best_ppl:.2f}")

    return {"task": "language_model", "best_ppl": best_ppl, "params_M": summary["total_params_M"]}
