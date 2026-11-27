"""Shared constants and small utilities."""

import os
import random
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
CLIP_SAMPLES = SAMPLE_RATE  # every example is padded / trimmed to exactly 1 s

# STFT parameters (chosen so the linear spectrogram is roughly square: 124 x 129)
FRAME_LENGTH = 255
FRAME_STEP = 128
FFT_LENGTH = 256

# Mel / MFCC parameters
N_MELS = 64
N_MFCC = 20
MEL_LOWER_HZ = 80.0
MEL_UPPER_HZ = 7_600.0

BACKGROUND_NOISE_DIR = "_background_noise_"
DEFAULT_SEED = 42

DEFAULT_OUTPUT_DIR = Path("outputs")


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy and (if installed) TensorFlow and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
