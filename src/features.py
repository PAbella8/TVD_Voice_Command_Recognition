"""Time-frequency representations computed with ``tf.signal``.

All functions take a waveform tensor of shape ``(..., 16000)`` and return an
"image" of shape ``(..., time_frames, bins, 1)`` ready for 2-D convolutions.
With the default parameters there are 124 time frames.
"""

import tensorflow as tf

from .config import (
    FFT_LENGTH,
    FRAME_LENGTH,
    FRAME_STEP,
    MEL_LOWER_HZ,
    MEL_UPPER_HZ,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
)

_EPS = 1e-6

_MEL_MATRIX = tf.signal.linear_to_mel_weight_matrix(
    num_mel_bins=N_MELS,
    num_spectrogram_bins=FFT_LENGTH // 2 + 1,
    sample_rate=SAMPLE_RATE,
    lower_edge_hertz=MEL_LOWER_HZ,
    upper_edge_hertz=MEL_UPPER_HZ,
)


def _stft_magnitude(waveform: tf.Tensor) -> tf.Tensor:
    stft = tf.signal.stft(
        waveform, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP, fft_length=FFT_LENGTH
    )
    return tf.abs(stft)


def linear_spectrogram(waveform: tf.Tensor) -> tf.Tensor:
    """Log-magnitude STFT: ``(..., 124, 129, 1)``."""
    return tf.math.log(_stft_magnitude(waveform) + _EPS)[..., tf.newaxis]


def _log_mel(waveform: tf.Tensor) -> tf.Tensor:
    power = tf.square(_stft_magnitude(waveform))
    mel = tf.tensordot(power, _MEL_MATRIX, axes=1)
    mel.set_shape(power.shape[:-1].concatenate([N_MELS]))
    return tf.math.log(mel + _EPS)


def log_mel_spectrogram(waveform: tf.Tensor) -> tf.Tensor:
    """Log-Mel power spectrogram: ``(..., 124, 64, 1)``."""
    return _log_mel(waveform)[..., tf.newaxis]


def mfcc(waveform: tf.Tensor) -> tf.Tensor:
    """First ``N_MFCC`` cepstral coefficients of the log-Mel spectrogram: ``(..., 124, 20, 1)``."""
    coeffs = tf.signal.mfccs_from_log_mel_spectrograms(_log_mel(waveform))
    return coeffs[..., :N_MFCC, tf.newaxis]


FEATURES = {
    "linear": linear_spectrogram,
    "mel": log_mel_spectrogram,
    "mfcc": mfcc,
}
