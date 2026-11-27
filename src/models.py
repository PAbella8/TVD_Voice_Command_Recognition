"""Keras models trained from scratch on time-frequency features.

Every builder receives the input shape ``(time, bins, 1)``, the number of classes and
a ``Normalization`` layer already adapted on the training set, and returns an
uncompiled model that outputs logits.
"""

from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers, regularizers

# --------------------------------------------------------------------------- #
# Custom layers
# --------------------------------------------------------------------------- #


@keras.saving.register_keras_serializable(package="vcr")
class SpecAugment(layers.Layer):
    """Random time and frequency masking (Park et al., 2019), active only in training.

    Expects normalized inputs of shape ``(batch, time, freq, 1)``; masked cells are
    set to 0, i.e. to the training-set mean.
    """

    def __init__(self, time_masks=2, max_time=12, freq_masks=2, max_freq=8, **kwargs):
        super().__init__(**kwargs)
        self.time_masks = time_masks
        self.max_time = max_time
        self.freq_masks = freq_masks
        self.max_freq = max_freq

    @staticmethod
    def _band_mask(batch, length, max_width, axis_shape):
        width = tf.random.uniform([batch], 0, max_width + 1, dtype=tf.int32)
        start = tf.cast(
            tf.random.uniform([batch]) * tf.cast(tf.maximum(length - width + 1, 1), tf.float32),
            tf.int32,
        )
        idx = tf.range(length)[tf.newaxis, :]
        band = (idx >= start[:, tf.newaxis]) & (idx < (start + width)[:, tf.newaxis])
        return tf.reshape(tf.cast(band, tf.float32), axis_shape)

    def call(self, inputs, training=None):
        if not training:
            return inputs
        shape = tf.shape(inputs)
        batch, n_time, n_freq = shape[0], shape[1], shape[2]
        keep = tf.ones_like(inputs)
        for _ in range(self.time_masks):
            keep *= 1.0 - self._band_mask(batch, n_time, self.max_time, [batch, n_time, 1, 1])
        for _ in range(self.freq_masks):
            keep *= 1.0 - self._band_mask(batch, n_freq, self.max_freq, [batch, 1, n_freq, 1])
        return inputs * keep

    def get_config(self):
        return {
            **super().get_config(),
            "time_masks": self.time_masks,
            "max_time": self.max_time,
            "freq_masks": self.freq_masks,
            "max_freq": self.max_freq,
        }


@keras.saving.register_keras_serializable(package="vcr")
class PositionEmbedding(layers.Layer):
    """Learned absolute position embedding added to a ``(batch, seq, dim)`` sequence."""

    def __init__(self, max_length, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_length = max_length
        self.embed_dim = embed_dim
        self.pos_emb = layers.Embedding(input_dim=max_length, output_dim=embed_dim)

    def call(self, x):
        positions = tf.range(tf.shape(x)[1])
        return x + self.pos_emb(positions)

    def get_config(self):
        return {**super().get_config(), "max_length": self.max_length, "embed_dim": self.embed_dim}


@keras.saving.register_keras_serializable(package="vcr")
class TransformerBlock(layers.Layer):
    """Pre-norm Transformer encoder block (self-attention + GELU feed-forward)."""

    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        self.att = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=rate
        )
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="gelu"), layers.Dense(embed_dim)]
        )
        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = layers.Dropout(rate)
        self.drop2 = layers.Dropout(rate)

    def call(self, x, training=None):
        h = self.norm1(x)
        x = x + self.drop1(self.att(h, h, training=training), training=training)
        h = self.norm2(x)
        return x + self.drop2(self.ffn(h), training=training)

    def get_config(self):
        return {
            **super().get_config(),
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate,
        }


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #


def _conv_block(x, filters, regularized):
    if regularized:
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
    else:
        x = layers.Conv2D(filters, 3, activation="relu")(x)
    return layers.MaxPooling2D()(x)


def _l2(regularized):
    return regularizers.l2(1e-4) if regularized else None


# --------------------------------------------------------------------------- #
# Model builders
# --------------------------------------------------------------------------- #


def cnn_baseline(input_shape, num_classes, norm, **_):
    """The small CNN from the TensorFlow "Simple audio recognition" tutorial."""
    inputs = keras.Input(shape=input_shape)
    x = layers.Resizing(32, 32)(inputs)
    x = norm(x)
    x = layers.Conv2D(32, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(num_classes)(x)
    return keras.Model(inputs, outputs, name="cnn_baseline")


def cnn(input_shape, num_classes, norm, regularized=True, **_):
    """Two conv blocks on a 32x32 downsampled input.

    ``regularized=True`` adds BatchNorm, dropout and L2 weight decay.
    """
    inputs = keras.Input(shape=input_shape)
    x = norm(inputs)
    x = layers.Resizing(32, 32)(x)
    x = _conv_block(x, 32, regularized)
    x = _conv_block(x, 64, regularized)
    if regularized:
        x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=_l2(regularized))(x)
    if regularized:
        x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes)(x)
    return keras.Model(inputs, outputs, name="cnn" if regularized else "cnn_simple")


def crnn(input_shape, num_classes, norm, cell="lstm", bidirectional=False, units=128, **_):
    """Convolutional front-end followed by a recurrent layer over the time axis.

    The input keeps its full resolution; two 2x2 poolings turn ``(124, 64)`` into
    31 time steps of ``16 * 64`` features each.
    """
    rnn_cls = {"lstm": layers.LSTM, "gru": layers.GRU}[cell]
    inputs = keras.Input(shape=input_shape)
    x = norm(inputs)
    x = _conv_block(x, 32, regularized=True)
    x = _conv_block(x, 64, regularized=True)
    x = layers.Dropout(0.3)(x)
    x = layers.Reshape((x.shape[1], x.shape[2] * x.shape[3]))(x)  # (time, freq * channels)
    rnn = rnn_cls(units, kernel_regularizer=regularizers.l2(1e-4))
    x = layers.Bidirectional(rnn)(x) if bidirectional else rnn(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes)(x)
    name = f"crnn_{'bi' if bidirectional else ''}{cell}"
    return keras.Model(inputs, outputs, name=name)


def transformer(
    input_shape, num_classes, norm, embed_dim=64, num_heads=4, ff_dim=256, num_blocks=4, **_
):
    """Transformer encoder over spectrogram frames, with SpecAugment during training."""
    n_time, n_freq = input_shape[0], input_shape[1]
    inputs = keras.Input(shape=input_shape)
    x = norm(inputs)
    x = SpecAugment()(x)
    x = layers.Reshape((n_time, n_freq))(x)
    x = layers.Dense(embed_dim)(x)
    x = PositionEmbedding(n_time, embed_dim)(x)
    for _ in range(num_blocks):
        x = TransformerBlock(embed_dim, num_heads, ff_dim)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes)(x)
    return keras.Model(inputs, outputs, name="transformer")


BUILDERS = {
    "cnn_baseline": cnn_baseline,
    "cnn": cnn,
    "crnn": crnn,
    "transformer": transformer,
}
