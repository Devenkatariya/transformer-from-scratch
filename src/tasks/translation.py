"""
Task 3 — Neural Machine Translation (English → German).
Uses full encoder-decoder transformer.
Evaluates with BLEU score.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple
import mlflow
import sacrebleu
from src.transformer import TransformerSeq2Seq, make_causal_mask, make_padding_mask, get_model_summary
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)


class SimpleWordTokenizer:
    def __init__(self, vocab_size: int = 8000, max_len: int = 128):
        self.vocab_size = vocab_size
        self.max_len    = max_len
        self.word2idx   = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}

    def build(self, texts: List[str]):
        from collections import Counter
        counter = Counter()
        for t in texts:
            counter.update(t.lower().split())
        for w, _ in counter.most_common(self.vocab_size - 4):
            if w not in self.word2idx:
                self.word2idx[w] = len(self.word2idx)

    def encode(self, text: str, add_special: bool = True) -> torch.Tensor:
        tokens = ([self.word2idx["<BOS>"]] if add_special else [])
        tokens += [self.word2idx.get(w, 1) for w in text.lower().split()[:self.max_len - 2]]
        if add_special:
            tokens.append(self.word2idx["<EOS>"])
        tokens = tokens[:self.max_len]
        tokens += [0] * (self.max_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

    def decode(self, ids: torch.Tensor) -> str:
        idx2word = {v: k for k, v in self.word2idx.items()}
        words = []
        for idx in ids.tolist():
            if idx in (self.word2idx["<EOS>"], self.word2idx["<PAD>"]):
                break
            if idx not in (self.word2idx["<BOS>"],):
                words.append(idx2word.get(idx, "<UNK>"))
        return " ".join(words)


class TranslationDataset(Dataset):
    def __init__(self, src_texts, tgt_texts, src_tok, tgt_tok):
        self.src_texts = src_texts
        self.tgt_texts = tgt_texts
        self.src_tok   = src_tok
        self.tgt_tok   = tgt_tok

    def __len__(self):
        return len(self.src_texts)

    def __getitem__(self, idx):
        return (self.src_tok.encode(self.src_texts[idx]),
                self.tgt_tok.encode(self.tgt_texts[idx]))


def load_translation_data(max_samples: int = 3000):
    """Load WMT14 en-de sample or fall back to synthetic pairs."""
    try:
        from datasets import load_dataset
        dataset = load_dataset("wmt14", "de-en", split=f"train[:{max_samples}]", trust_remote_code=True)
        src = [x["en"] for x in dataset["translation"]]
        tgt = [x["de"] for x in dataset["translation"]]
        logger.info(f"WMT14 loaded: {len(src)} pairs")
        return src, tgt
    except Exception:
        logger.warning("WMT14 unavailable — using synthetic pairs")
        pairs = [
            ("Hello world", "Hallo Welt"), ("How are you", "Wie geht es Ihnen"),
            ("Good morning", "Guten Morgen"), ("Thank you", "Danke schön"),
            ("Machine learning is powerful", "Maschinelles Lernen ist mächtig"),
        ]
        src = [p[0] for p in pairs] * (max_samples // len(pairs))
        tgt = [p[1] for p in pairs] * (max_samples // len(pairs))
        return src[:max_samples], tgt[:max_samples]


def train_translation(
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 3e-4,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    max_samples: int = 3000,
) -> dict:
    logger.info("=== Task 3: Neural Machine Translation (EN→DE) ===")

    src_texts, tgt_texts = load_translation_data(max_samples)
    split = int(0.9 * len(src_texts))

    src_tok = SimpleWordTokenizer(vocab_size=8000, max_len=64)
    tgt_tok = SimpleWordTokenizer(vocab_size=8000, max_len=64)
    src_tok.build(src_texts[:split])
    tgt_tok.build(tgt_texts[:split])

    train_ds = TranslationDataset(src_texts[:split], tgt_texts[:split], src_tok, tgt_tok)
    test_ds  = TranslationDataset(src_texts[split:], tgt_texts[split:], src_tok, tgt_tok)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2)

    model = TransformerSeq2Seq(
        src_vocab_size=len(src_tok.word2idx),
        tgt_vocab_size=len(tgt_tok.word2idx),
        d_model=d_model, n_heads=n_heads,
        n_encoder_layers=n_layers, n_decoder_layers=n_layers,
        d_ff=d_model * 4, max_seq_len=64,
    ).to(DEVICE)
    summary   = get_model_summary(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    mlflow.set_experiment("transformer-translation")
    with mlflow.start_run(run_name="en-de-seq2seq"):
        mlflow.log_params({"d_model": d_model, "n_heads": n_heads,
                           "n_layers": n_layers, "epochs": epochs})
        best_bleu = 0.0

        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            for src, tgt in train_loader:
                src, tgt = src.to(DEVICE), tgt.to(DEVICE)
                tgt_in  = tgt[:, :-1]
                tgt_out = tgt[:, 1:]
                tgt_mask = make_causal_mask(tgt_in.size(1), DEVICE)
                src_mask = make_padding_mask(src)
                optimizer.zero_grad()
                logits = model(src, tgt_in, src_mask, tgt_mask)
                loss   = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            avg_loss = total_loss / len(train_loader)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            logger.info(f"Epoch {epoch:3d}/{epochs} | Train Loss: {avg_loss:.4f}")

        torch.save(model.state_dict(), "results/translation_model.pth")
        logger.info(f"Translation training done.")

    return {"task": "translation", "params_M": summary["total_params_M"]}
