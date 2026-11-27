"""Catalogue of every experiment reported in the README.

Keeping them in one place makes runs reproducible by name:
``python -m src.train --experiment crnn_bilstm_mel``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class KerasExperiment:
    name: str
    family: str
    description: str
    features: str  # key of src.features.FEATURES
    builder: str  # key of src.models.BUILDERS
    builder_kwargs: dict = field(default_factory=dict)
    epochs: int = 50
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float | None = None  # set to use AdamW instead of Adam


@dataclass(frozen=True)
class PretrainedExperiment:
    name: str
    family: str
    description: str
    checkpoint: str  # Hugging Face model id
    unfrozen_layers: int = 2  # top encoder layers that are fine-tuned
    epochs: int = 15
    patience: int = 4
    lr_encoder: float = 1e-5
    lr_head: float = 1e-3
    batch_size: int = 32


EXPERIMENTS: dict[str, KerasExperiment | PretrainedExperiment] = {
    e.name: e
    for e in [
        # --- Feature comparison (same regularized CNN) -------------------------
        KerasExperiment(
            "cnn_baseline_linear", "CNN",
            "Tutorial baseline CNN, linear spectrogram",
            features="linear", builder="cnn_baseline", epochs=15, patience=3,
        ),
        KerasExperiment(
            "cnn_linear", "CNN", "CNN + BatchNorm/dropout/L2, linear spectrogram",
            features="linear", builder="cnn",
        ),
        KerasExperiment(
            "cnn_mfcc", "CNN", "CNN + BatchNorm/dropout/L2, MFCC",
            features="mfcc", builder="cnn",
        ),
        KerasExperiment(
            "cnn_mel_simple", "CNN", "CNN without regularization, log-Mel",
            features="mel", builder="cnn", builder_kwargs={"regularized": False},
        ),
        KerasExperiment(
            "cnn_mel", "CNN", "CNN + BatchNorm/dropout/L2, log-Mel",
            features="mel", builder="cnn",
        ),
        # --- Recurrent models on log-Mel --------------------------------------
        KerasExperiment(
            "crnn_lstm_mel", "CRNN", "Conv front-end + LSTM, log-Mel",
            features="mel", builder="crnn", builder_kwargs={"cell": "lstm"},
        ),
        KerasExperiment(
            "crnn_gru_mel", "CRNN", "Conv front-end + GRU, log-Mel",
            features="mel", builder="crnn", builder_kwargs={"cell": "gru"},
        ),
        KerasExperiment(
            "crnn_bilstm_mel", "CRNN", "Conv front-end + BiLSTM, log-Mel",
            features="mel", builder="crnn",
            builder_kwargs={"cell": "lstm", "bidirectional": True},
        ),
        KerasExperiment(
            "crnn_bigru_mel", "CRNN", "Conv front-end + BiGRU, log-Mel",
            features="mel", builder="crnn",
            builder_kwargs={"cell": "gru", "bidirectional": True},
        ),
        # --- Attention ---------------------------------------------------------
        KerasExperiment(
            "transformer_mel", "Transformer",
            "4-block pre-norm Transformer + SpecAugment, log-Mel",
            features="mel", builder="transformer",
            epochs=80, patience=10, weight_decay=1e-4,
        ),
        # --- Self-supervised pretrained encoders (PyTorch) ---------------------
        PretrainedExperiment(
            "wav2vec2", "Pretrained",
            "wav2vec 2.0 Base, top 2 layers fine-tuned, mean+max pooling head",
            checkpoint="facebook/wav2vec2-base",
        ),
        PretrainedExperiment(
            "hubert", "Pretrained",
            "HuBERT Base, top 2 layers fine-tuned, mean+max pooling head",
            checkpoint="facebook/hubert-base-ls960",
        ),
    ]
}

FAMILIES = ["CNN", "CRNN", "Transformer", "Pretrained"]
