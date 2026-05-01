"""
Full Transformer model — combines all components.

Three variants supported:
    1. Encoder-only  — for classification (like BERT)
    2. Decoder-only  — for language modeling (like GPT)
    3. Encoder-Decoder — for translation (like original paper)
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any, Tuple
from .embeddings import TransformerEmbedding
from .encoder import TransformerEncoder
from .decoder import TransformerDecoder, make_causal_mask, make_padding_mask
from src.utils import get_logger

logger = get_logger(__name__)


class TransformerEncoderModel(nn.Module):
    """
    Encoder-only transformer — for classification tasks.
    Uses [CLS] token pooling: the first token's representation
    is passed through a classification head.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        num_classes: int = 2,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model, max_seq_len, dropout)
        self.encoder   = TransformerEncoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )
        self._log_params()

    def _log_params(self):
        n = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info(f"TransformerEncoderModel | Params: {n:.2f}M")

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, list]:
        x, attn_weights = self.encoder(self.embedding(src), src_mask)
        cls_token = x[:, 0, :]          # [CLS] token pooling
        logits    = self.classifier(cls_token)
        return logits, attn_weights


class TransformerDecoderModel(nn.Module):
    """
    Decoder-only transformer — for causal language modeling.
    At each position predicts the next token given previous tokens.
    Architecture: GPT-style.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model, max_seq_len, dropout)
        # Decoder-only: use encoder layers (no cross-attention needed)
        self.encoder   = TransformerEncoder(d_model, n_heads, d_ff, n_layers, dropout)
        self.lm_head   = nn.Linear(d_model, vocab_size, bias=False)
        # Tie weights: embedding and lm_head share parameters (common in LMs)
        self.lm_head.weight = self.embedding.token_emb.embedding.weight
        self._log_params()

    def _log_params(self):
        n = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info(f"TransformerDecoderModel (LM) | Params: {n:.2f}M")

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        seq_len   = src.size(1)
        causal    = make_causal_mask(seq_len, src.device)
        x, _      = self.encoder(self.embedding(src), causal)
        return self.lm_head(x)   # (batch, seq, vocab_size)

    @torch.inference_mode()
    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
    ) -> torch.Tensor:
        """Autoregressive generation with top-k sampling."""
        generated = prompt.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(generated)[:, -1, :]   # last token logits
            logits = logits / temperature
            # Top-k filtering
            top_k_logits, top_k_idx = logits.topk(top_k, dim=-1)
            probs = torch.softmax(top_k_logits, dim=-1)
            next_token_pos = torch.multinomial(probs, 1)
            next_token     = top_k_idx.gather(-1, next_token_pos)
            generated = torch.cat([generated, next_token], dim=1)
        return generated


class TransformerSeq2Seq(nn.Module):
    """
    Full encoder-decoder transformer — for sequence-to-sequence tasks.
    Used for translation: English → German.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.src_embedding = TransformerEmbedding(src_vocab_size, d_model, max_seq_len, dropout)
        self.tgt_embedding = TransformerEmbedding(tgt_vocab_size, d_model, max_seq_len, dropout)
        self.encoder = TransformerEncoder(d_model, n_heads, d_ff, n_encoder_layers, dropout)
        self.decoder = TransformerDecoder(d_model, n_heads, d_ff, n_decoder_layers, dropout)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size, bias=False)
        self._log_params()

    def _log_params(self):
        n = sum(p.numel() for p in self.parameters()) / 1e6
        logger.info(f"TransformerSeq2Seq | Params: {n:.2f}M")

    def encode(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None):
        return self.encoder(self.src_embedding(src), src_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ):
        return self.decoder(self.tgt_embedding(tgt), enc_output, tgt_mask, src_mask)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        tgt_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        enc_output, _       = self.encode(src, src_mask)
        dec_output, _, _    = self.decode(tgt, enc_output, tgt_mask, src_mask)
        return self.output_proj(dec_output)   # (batch, tgt_seq, tgt_vocab)


def get_model_summary(model: nn.Module) -> Dict[str, Any]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params":       total,
        "trainable_params":   trainable,
        "total_params_M":     round(total / 1e6, 3),
        "trainable_params_M": round(trainable / 1e6, 3),
    }
