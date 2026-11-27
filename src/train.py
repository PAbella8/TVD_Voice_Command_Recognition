"""Train and evaluate one or more experiments.

Examples
--------
    # Quick smoke test on a laptop (CPU): 200 clips per split, 1 epoch
    python -m src.train --experiment cnn_mel --data-dir data/train --subset 200 --epochs 1

    # Full run of every Keras model on a GPU (e.g. a Kaggle notebook)
    python -m src.train --experiment keras --data-dir /kaggle/input/<competition>

Artifacts are written to ``<output-dir>/<experiment>/``.
"""

from __future__ import annotations

import argparse
import faulthandler
import time
import traceback
from pathlib import Path

from .config import DEFAULT_OUTPUT_DIR, DEFAULT_SEED, set_seed
from .data import load_splits
from .experiments import EXPERIMENTS, KerasExperiment, PretrainedExperiment


def build_feature_datasets(splits, feature_fn, batch_size: int, seed: int):
    """Waveforms -> features, cached in memory, batched and prefetched."""
    import tensorflow as tf

    from .data import tf_waveform_dataset

    datasets = {}
    for split, examples in splits.items():
        ds = tf_waveform_dataset(examples).map(
            lambda audio, label: (feature_fn(audio), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        ).cache()
        if split == "train":
            ds = ds.shuffle(min(len(examples), 20_000), seed=seed, reshuffle_each_iteration=True)
        datasets[split] = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return datasets


def train_keras(exp: KerasExperiment, splits, label_names, out_dir: Path, args) -> dict:
    import keras
    import numpy as np

    from .evaluation import write_artifacts
    from .features import FEATURES
    from .models import BUILDERS

    ds = build_feature_datasets(splits, FEATURES[exp.features], args.batch_size, args.seed)
    input_shape = tuple(ds["train"].element_spec[0].shape[1:])

    norm = keras.layers.Normalization(name="input_norm")
    norm.adapt(ds["train"].map(lambda x, _: x))

    model = BUILDERS[exp.builder](input_shape, len(label_names), norm, **exp.builder_kwargs)
    optimizer = (
        keras.optimizers.AdamW(exp.learning_rate, weight_decay=exp.weight_decay)
        if exp.weight_decay
        else keras.optimizers.Adam(exp.learning_rate)
    )
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=exp.patience, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=max(2, exp.patience // 3), min_lr=1e-5,
            verbose=1,
        ),
    ]
    start = time.time()
    fit = model.fit(
        ds["train"], validation_data=ds["validation"],
        epochs=args.epochs or exp.epochs, callbacks=callbacks, verbose=2,
    )
    train_time = time.time() - start

    test_loss, _ = model.evaluate(ds["test"], verbose=0)
    y_pred = np.argmax(model.predict(ds["test"], verbose=0), axis=1)
    y_true = np.concatenate([y.numpy() for _, y in ds["test"]])

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(out_dir / "model.keras")
    history = {k: [float(v) for v in vals] for k, vals in fit.history.items()}
    return write_artifacts(
        out_dir, exp, history, y_true, y_pred, label_names,
        extra={
            "framework": "keras",
            "features": exp.features,
            "input_shape": list(input_shape),
            "test_loss": float(test_loss),
            "parameters": int(model.count_params()),
            "train_time_s": round(train_time, 1),
            "n_examples": {s: len(e) for s, e in splits.items()},
        },
    )


def _expand(names: list[str]) -> list[str]:
    selected: list[str] = []
    for name in names:
        if name == "all":
            selected += list(EXPERIMENTS)
        elif name == "keras":
            selected += [n for n, e in EXPERIMENTS.items() if isinstance(e, KerasExperiment)]
        elif name == "pretrained":
            selected += [n for n, e in EXPERIMENTS.items() if isinstance(e, PretrainedExperiment)]
        elif name in EXPERIMENTS:
            selected.append(name)
        else:
            raise SystemExit(f"Unknown experiment '{name}'. Options: {', '.join(EXPERIMENTS)}")
    return list(dict.fromkeys(selected))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", nargs="+", required=True,
                        help="Experiment name(s), or 'all' / 'keras' / 'pretrained'.")
    parser.add_argument("--data-dir", required=True,
                        help="Folder containing audio/ and the split lists (or any parent).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--subset", type=int, default=None,
                        help="Keep at most N examples per split (smoke tests).")
    parser.add_argument("--epochs", type=int, default=None, help="Override the epoch budget.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip experiments that already have metrics.json.")
    args = parser.parse_args(argv)
    faulthandler.enable()  # print a traceback even if the process crashes hard

    if any(isinstance(EXPERIMENTS[n], KerasExperiment) for n in _expand(args.experiment)):
        import tensorflow as tf

        # Allocate GPU memory on demand so PyTorch can share the device afterwards.
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)

    splits, label_names = load_splits(args.data_dir, subset=args.subset, seed=args.seed)
    print({s: len(e) for s, e in splits.items()}, f"{len(label_names)} classes", flush=True)

    failed = []
    for name in _expand(args.experiment):
        exp = EXPERIMENTS[name]
        out_dir = args.output_dir / name
        if args.skip_existing and (out_dir / "metrics.json").exists():
            print(f"Skipping {name}: results already exist.", flush=True)
            continue
        print(f"\n=== {name}: {exp.description} ===", flush=True)
        if not isinstance(exp, KerasExperiment):
            from .pretrained import train_pretrained  # imports torch, so it gets seeded
        set_seed(args.seed)
        try:
            if isinstance(exp, KerasExperiment):
                metrics = train_keras(exp, splits, label_names, out_dir, args)
            else:
                metrics = train_pretrained(exp, splits, label_names, out_dir, args)
        except Exception:
            # Keep going with the remaining experiments; report the failures at the end.
            traceback.print_exc()
            failed.append(name)
            continue
        print(f"{name}: test accuracy {100 * metrics['test_accuracy']:.2f}% "
              f"(macro-F1 {100 * metrics['test_macro_f1']:.2f}%)", flush=True)

    if failed:
        raise SystemExit(f"Failed experiments: {', '.join(failed)}")


if __name__ == "__main__":
    main()
