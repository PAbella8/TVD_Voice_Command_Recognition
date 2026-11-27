"""Classify WAV files with a trained experiment.

    python -m src.predict --experiment crnn_bilstm_mel --input my_recordings/
    python -m src.predict --experiment wav2vec2 --input clip.wav --csv predictions.csv

Input clips should be 16 kHz, 16-bit mono WAV files; longer clips are cut to their
first second and shorter ones are zero-padded. Prints (and optionally saves) the
predicted label and its probability for each file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_OUTPUT_DIR
from .data import Example, read_waveform
from .experiments import EXPERIMENTS, KerasExperiment


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def logits_keras(exp: KerasExperiment, model_dir: Path, files: list[Path], batch_size: int):
    import keras
    import tensorflow as tf

    from . import models  # noqa: F401  (registers the custom layers)
    from .data import tf_waveform_dataset
    from .features import FEATURES

    model = keras.models.load_model(model_dir / "model.keras")
    ds = (
        tf_waveform_dataset([Example(str(f), 0, 0) for f in files])
        .map(lambda audio, _: FEATURES[exp.features](audio), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
    )
    return model.predict(ds, verbose=0)


def logits_pretrained(exp, model_dir: Path, files: list[Path], num_classes: int, batch_size: int):
    import torch

    from .pretrained import Collator, load_classifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(model_dir, exp, num_classes, device)
    collate = Collator(exp.checkpoint)
    out = []
    with torch.no_grad():
        for i in range(0, len(files), batch_size):
            inputs, _ = collate([(read_waveform(str(f)), 0) for f in files[i : i + batch_size]])
            out.append(model(inputs.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Classify WAV files with a trained model.")
    parser.add_argument("--experiment", required=True, choices=list(EXPERIMENTS))
    parser.add_argument("--input", required=True, type=Path, help="A .wav file or a folder.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Where the trained experiments live.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to save results.")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)

    exp = EXPERIMENTS[args.experiment]
    model_dir = args.output_dir / exp.name
    label_names = [str(n) for n in np.load(model_dir / "predictions.npz")["label_names"]]

    files = [args.input] if args.input.is_file() else sorted(args.input.rglob("*.wav"))
    if not files:
        raise SystemExit(f"No .wav files found at {args.input}")

    if isinstance(exp, KerasExperiment):
        logits = logits_keras(exp, model_dir, files, args.batch_size)
    else:
        logits = logits_pretrained(exp, model_dir, files, len(label_names), args.batch_size)
    probs = _softmax(np.asarray(logits))

    results = pd.DataFrame({
        "file": [str(f) for f in files],
        "label": [label_names[i] for i in probs.argmax(axis=1)],
        "probability": probs.max(axis=1).round(4),
    })
    print(results.to_string(index=False))
    if args.csv:
        results.to_csv(args.csv, index=False)
        print(f"\nSaved {len(results)} predictions to {args.csv}")


if __name__ == "__main__":
    main()
