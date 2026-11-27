"""Metrics, artifacts and figures shared by the Keras and PyTorch training loops."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"


def _style(ax):
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c2c2c2")
    ax.tick_params(colors=INK_SECONDARY)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2))


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def summarize_predictions(y_true, y_pred, label_names) -> dict:
    """Accuracy, macro-F1 and per-class recall."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, len(label_names))
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(tp), where=(precision + recall) > 0,
    )
    present = support > 0
    return {
        "test_accuracy": float((y_true == y_pred).mean()),
        "test_macro_f1": float(f1[present].mean()),
        "per_class_recall": {n: float(r) for n, r, p in zip(label_names, recall, present) if p},
    }


def plot_history(history: dict, title: str, path: Path) -> None:
    """Loss and accuracy curves (train vs validation)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    epochs = np.arange(1, len(history["loss"]) + 1)
    for ax, key, ylabel in [(axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy (%)")]:
        scale = 100 if key == "accuracy" else 1
        ax.plot(epochs, scale * np.asarray(history[key]), color=TRAIN_COLOR, lw=2, label="train")
        ax.plot(epochs, scale * np.asarray(history[f"val_{key}"]), color=VAL_COLOR, lw=2,
                label="validation")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        _style(ax)
        ax.legend(frameon=False, labelcolor=INK_SECONDARY)
    axes[0].set_ylim(bottom=0)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, label_names, title: str, path: Path) -> None:
    """Row-normalized confusion matrix (each row shows how one true class was predicted)."""
    cm = confusion_matrix(y_true, y_pred, len(label_names)).astype(float)
    cm = np.divide(cm, cm.sum(axis=1, keepdims=True), out=np.zeros_like(cm),
                   where=cm.sum(axis=1, keepdims=True) > 0)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(label_names))
    ax.set_xticks(ticks, label_names, rotation=90, fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(ticks, label_names, fontsize=8, color=INK_SECONDARY)
    ax.set_xlabel("Predicted label", color=INK_SECONDARY)
    ax.set_ylabel("True label", color=INK_SECONDARY)
    ax.set_title(title, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Fraction of true-class examples", color=INK_SECONDARY)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_artifacts(
    out_dir: Path,
    experiment,
    history: dict,
    y_true,
    y_pred,
    label_names,
    extra: dict,
) -> dict:
    """Save metrics.json, history.json, predictions.npz and both figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "experiment": experiment.name,
        "family": experiment.family,
        "description": experiment.description,
        **summarize_predictions(y_true, y_pred, label_names),
        "best_val_accuracy": float(max(history["val_accuracy"])),
        "epochs_trained": len(history["loss"]),
        **extra,
    }
    save_json(metrics, out_dir / "metrics.json")
    save_json(history, out_dir / "history.json")
    np.savez_compressed(out_dir / "predictions.npz", y_true=np.asarray(y_true),
                        y_pred=np.asarray(y_pred), label_names=np.asarray(label_names))
    plot_history(history, experiment.description, out_dir / "curves.png")
    plot_confusion(y_true, y_pred, label_names,
                   f"{experiment.description}: test accuracy {100 * metrics['test_accuracy']:.1f}%",
                   out_dir / "confusion_matrix.png")
    return metrics
