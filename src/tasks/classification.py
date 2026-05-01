"""
Task 1 — Sentiment Classification on IMDB.
Uses encoder-only transformer with [CLS] pooling.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Tuple, Dict
import mlflow
from src.transformer import TransformerEncoderModel, get_model_summary
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)


class SimpleTokenizer:
    """Basic word-level tokenizer for IMDB."""

    def __init__(self, vocab_size: int = 10000, max_len: int = 256):
        self.vocab_size = vocab_size
        self.max_len    = max_len
        self.word2idx   = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2}
        self.built      = False

    def build_vocab(self, texts):
        from collections import Counter
        counter = Counter()
        for text in texts:
            counter.update(text.lower().split())
        for word, _ in counter.most_common(self.vocab_size - 3):
            self.word2idx[word] = len(self.word2idx)
        self.built = True
        logger.info(f"Vocabulary built: {len(self.word2idx)} tokens")

    def encode(self, text: str) -> torch.Tensor:
        tokens = [self.word2idx.get("<CLS>")]
        for word in text.lower().split()[:self.max_len - 1]:
            tokens.append(self.word2idx.get(word, 1))
        # Pad or truncate
        tokens = tokens[:self.max_len]
        tokens += [0] * (self.max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)


class IMDBDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.tokenizer.encode(self.texts[idx]), torch.tensor(self.labels[idx], dtype=torch.long)


def load_imdb_data(max_samples: int = 5000):
    """Load IMDB from HuggingFace datasets."""
    from datasets import load_dataset
    dataset = load_dataset("imdb")
    train = dataset["train"].select(range(min(max_samples, len(dataset["train"]))))
    test  = dataset["test"].select(range(min(max_samples // 5, len(dataset["test"]))))
    return (
        [x["text"] for x in train], [x["label"] for x in train],
        [x["text"] for x in test],  [x["label"] for x in test],
    )


def train_classifier(
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 3e-4,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    max_samples: int = 5000,
) -> Dict:
    logger.info("=== Task 1: Sentiment Classification (IMDB) ===")

    # Data
    train_texts, train_labels, test_texts, test_labels = load_imdb_data(max_samples)
    tokenizer = SimpleTokenizer(vocab_size=10000, max_len=256)
    tokenizer.build_vocab(train_texts)

    train_ds = IMDBDataset(train_texts, train_labels, tokenizer)
    test_ds  = IMDBDataset(test_texts,  test_labels,  tokenizer)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    # Model
    model     = TransformerEncoderModel(
        vocab_size=len(tokenizer.word2idx), d_model=d_model,
        n_heads=n_heads, n_layers=n_layers, d_ff=d_model*4,
        num_classes=2, max_seq_len=256,
    ).to(DEVICE)
    summary   = get_model_summary(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mlflow.set_experiment("transformer-classification")
    with mlflow.start_run(run_name="imdb-encoder-transformer"):
        mlflow.log_params({"d_model": d_model, "n_heads": n_heads, "n_layers": n_layers,
                           "lr": lr, "epochs": epochs, "params_M": summary["total_params_M"]})

        best_acc = 0.0
        for epoch in range(1, epochs + 1):
            # Train
            model.train()
            train_correct, train_total = 0, 0
            for tokens, labels in train_loader:
                tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                logits, _ = model(tokens)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_correct += (logits.argmax(1) == labels).sum().item()
                train_total   += labels.size(0)

            # Eval
            model.eval()
            test_correct, test_total = 0, 0
            with torch.no_grad():
                for tokens, labels in test_loader:
                    tokens, labels = tokens.to(DEVICE), labels.to(DEVICE)
                    logits, _ = model(tokens)
                    test_correct += (logits.argmax(1) == labels).sum().item()
                    test_total   += labels.size(0)

            scheduler.step()
            train_acc = train_correct / train_total
            test_acc  = test_correct  / test_total
            best_acc  = max(best_acc, test_acc)

            mlflow.log_metrics({"train_acc": train_acc, "test_acc": test_acc}, step=epoch)
            logger.info(f"Epoch {epoch:3d}/{epochs} | Train: {train_acc:.4f} | Test: {test_acc:.4f}")

        mlflow.log_metric("best_test_acc", best_acc)
        torch.save(model.state_dict(), "results/classifier_model.pth")
        logger.info(f"Classification done. Best test accuracy: {best_acc:.4f}")

    return {"task": "classification", "best_acc": best_acc, "params_M": summary["total_params_M"]}
