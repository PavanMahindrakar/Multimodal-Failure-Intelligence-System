"""
Multimodal deep learning model for FD001-style data (PyTorch).

Modalities:
1) Time-series: LSTM encoder over sensor windows (T x F)
2) Tabular: MLP over engineered rolling features
3) Text: TF-IDF vectorizer (sklearn) + small MLP projection

Fusion:
- Concatenate modality embeddings -> classification head

Why these choices:
- LSTM is a strong, simple baseline for sequential sensor degradation dynamics.
- Tabular MLP captures engineered statistics (mean/std/slope) that can be predictive and stabilize learning.
- TF-IDF is a robust bag-of-words baseline for rule-based maintenance logs (short, sparse text).
- Concatenation fusion is simple, interpretable, and works well as a first multimodal baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ---------------------------
# TF-IDF utilities (sklearn)
# ---------------------------
def build_tfidf_vectorizer(
    *,
    max_features: int = 5000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> "TfidfVectorizer":
    """
    Build a TF-IDF vectorizer for short maintenance logs.

    Notes:
    - Bigrams help capture phrases like "thermal anomaly" or "maintenance required".
    - max_features keeps the dimensionality manageable for a small dense projection layer.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        lowercase=True,
        strip_accents="unicode",
    )


def tfidf_transform_to_dense(
    vectorizer: "TfidfVectorizer",
    texts,
    *,
    dtype=np.float32,
) -> np.ndarray:
    """
    Transform text logs into a dense TF-IDF array.

    PyTorch expects dense tensors; for large corpora you might prefer sparse handling,
    but FD001 logs are typically small enough for a dense representation.
    """
    X = vectorizer.transform(texts)  # scipy sparse
    return X.toarray().astype(dtype)


# ---------------------------
# Encoders
# ---------------------------
class LSTMTimeSeriesEncoder(nn.Module):
    """
    LSTM encoder for time-series windows.

    Input:  x_ts shape (B, T, F)
    Output: embedding shape (B, H) using the last layer hidden state.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        # If bidirectional, hidden state is concatenation of (forward, backward)
        self.output_size = hidden_size * (2 if bidirectional else 1)

    def forward(self, x_ts: torch.Tensor) -> torch.Tensor:
        # We use the final hidden state (h_n) as a compact summary of the window.
        # This is a common baseline and avoids needing attention/pooling.
        _, (h_n, _) = self.lstm(x_ts)
        if self.bidirectional:
            # h_n: (num_layers*2, B, H). Take last layer's forward/backward and concat.
            h_fwd = h_n[-2]
            h_bwd = h_n[-1]
            return torch.cat([h_fwd, h_bwd], dim=1)
        # h_n: (num_layers, B, H). Take last layer.
        return h_n[-1]


class MLPEncoder(nn.Module):
    """Generic feedforward encoder for tabular or TF-IDF features."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )
        self.output_size = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------
# Multimodal fusion model
# ---------------------------
@dataclass(frozen=True)
class MultimodalModelConfig:
    """Architecture hyperparameters."""

    # Time-series encoder
    ts_hidden: int = 128
    ts_layers: int = 2
    ts_dropout: float = 0.1
    ts_bidirectional: bool = False

    # Tabular encoder
    tab_hidden: int = 128
    tab_embed: int = 64
    tab_dropout: float = 0.1

    # Text encoder (TF-IDF -> dense projection)
    text_hidden: int = 128
    text_embed: int = 64
    text_dropout: float = 0.1

    # Fusion head
    fusion_hidden: int = 128
    fusion_dropout: float = 0.2


class MultimodalFailureSoonClassifier(nn.Module):
    """
    Multimodal classifier with late fusion (concatenation).

    Inputs
    ------
    x_ts:   (B, T, F_ts) float
    x_tab:  (B, F_tab) float
    x_txt:  (B, F_tfidf) float

    Output
    ------
    logits: (B,) raw logits for binary classification (use BCEWithLogitsLoss)
    """

    def __init__(
        self,
        *,
        ts_input_size: int,
        tab_input_dim: int,
        text_input_dim: int,
        cfg: MultimodalModelConfig = MultimodalModelConfig(),
    ):
        super().__init__()
        self.cfg = cfg

        self.ts_encoder = LSTMTimeSeriesEncoder(
            input_size=ts_input_size,
            hidden_size=cfg.ts_hidden,
            num_layers=cfg.ts_layers,
            dropout=cfg.ts_dropout,
            bidirectional=cfg.ts_bidirectional,
        )

        self.tab_encoder = MLPEncoder(
            input_dim=tab_input_dim,
            hidden_dim=cfg.tab_hidden,
            output_dim=cfg.tab_embed,
            dropout=cfg.tab_dropout,
        )

        self.text_encoder = MLPEncoder(
            input_dim=text_input_dim,
            hidden_dim=cfg.text_hidden,
            output_dim=cfg.text_embed,
            dropout=cfg.text_dropout,
        )

        fused_dim = self.ts_encoder.output_size + self.tab_encoder.output_size + self.text_encoder.output_size

        # A slightly larger head helps model cross-modal interactions post-concat.
        self.head = nn.Sequential(
            nn.Linear(fused_dim, cfg.fusion_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.fusion_dropout),
            nn.Linear(cfg.fusion_hidden, 1),
        )

    def forward(
        self,
        x_ts: torch.Tensor,
        x_tab: torch.Tensor,
        x_txt: torch.Tensor,
    ) -> torch.Tensor:
        z_ts = self.ts_encoder(x_ts)
        z_tab = self.tab_encoder(x_tab)
        z_txt = self.text_encoder(x_txt)

        z = torch.cat([z_ts, z_tab, z_txt], dim=1)
        logits = self.head(z).squeeze(1)
        return logits


# ---------------------------
# Minimal usage snippet (optional)
# ---------------------------
def _shape_sanity_check():
    """Quick forward-pass sanity check (not a training script)."""
    B, T, F_ts = 8, 30, 6
    F_tab = 18
    F_txt = 1000

    model = MultimodalFailureSoonClassifier(ts_input_size=F_ts, tab_input_dim=F_tab, text_input_dim=F_txt)
    x_ts = torch.randn(B, T, F_ts)
    x_tab = torch.randn(B, F_tab)
    x_txt = torch.randn(B, F_txt)
    logits = model(x_ts, x_tab, x_txt)
    assert logits.shape == (B,)


if __name__ == "__main__":
    _shape_sanity_check()

