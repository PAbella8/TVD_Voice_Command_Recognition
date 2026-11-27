"""Fine-tuning of self-supervised speech encoders (wav2vec 2.0, HuBERT) in PyTorch.

Both models share the same recipe: the whole encoder is frozen except its top
``unfrozen_layers`` Transformer layers, and a linear head is trained on the
concatenation of mean- and max-pooled frame embeddings. The encoder layers and the
head use different learning rates.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoFeatureExtractor, AutoModel

from .config import SAMPLE_RATE
from .data import Example, read_waveform
from .evaluation import write_artifacts
from .experiments import PretrainedExperiment


class WaveformDataset(Dataset):
    def __init__(self, examples: list[Example]):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        e = self.examples[i]
        return read_waveform(e.path, e.offset), e.label


class Collator:
    """Applies the checkpoint's own feature extractor (e.g. zero-mean / unit-variance)."""

    def __init__(self, checkpoint: str):
        self.extractor = AutoFeatureExtractor.from_pretrained(checkpoint)

    def __call__(self, batch):
        waves, labels = zip(*batch)
        inputs = self.extractor(list(waves), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        return inputs.input_values, torch.tensor(labels, dtype=torch.long)


class SpeechClassifier(nn.Module):
    def __init__(self, checkpoint: str, num_classes: int, unfrozen_layers: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(checkpoint)
        self.encoder.requires_grad_(False)
        self.tuned_layers = self.encoder.encoder.layers[-unfrozen_layers:]
        self.tuned_layers.requires_grad_(True)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(2 * hidden, num_classes)

    def forward(self, input_values):
        frames = self.encoder(input_values).last_hidden_state  # (batch, frames, hidden)
        pooled = torch.cat([frames.mean(dim=1), frames.amax(dim=1)], dim=1)
        return self.head(self.dropout(pooled))


def _run_epoch(model, loader, device, optimizer=None, scaler=None, desc=""):
    train = optimizer is not None
    model.train(train)
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, seen = 0.0, 0, 0
    all_preds, all_labels = [], []
    use_amp = device.type == "cuda"
    for inputs, labels in tqdm(loader, desc=desc, leave=False, disable=None):
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=use_amp):
            logits = model(inputs)
            loss = criterion(logits.float(), labels)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        correct += (preds == labels).sum().item()
        seen += labels.size(0)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    return total_loss / seen, correct / seen, np.concatenate(all_labels), np.concatenate(all_preds)


def train_pretrained(
    exp: PretrainedExperiment, splits, label_names, out_dir: Path, args
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    collate = Collator(exp.checkpoint)
    loaders = {
        split: DataLoader(
            WaveformDataset(examples), batch_size=exp.batch_size, shuffle=(split == "train"),
            num_workers=2, collate_fn=collate, pin_memory=device.type == "cuda",
        )
        for split, examples in splits.items()
    }

    model = SpeechClassifier(exp.checkpoint, len(label_names), exp.unfrozen_layers).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.tuned_layers.parameters(), "lr": exp.lr_encoder},
        {"params": model.head.parameters(), "lr": exp.lr_head},
    ])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    best_loss, best_state, bad_epochs = float("inf"), None, 0
    epochs = args.epochs or exp.epochs
    start = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc, _, _ = _run_epoch(model, loaders["train"], device, optimizer, scaler,
                                           desc=f"epoch {epoch} train")
        va_loss, va_acc, _, _ = _run_epoch(model, loaders["validation"], device,
                                           desc=f"epoch {epoch} val")
        for key, value in zip(history, (tr_loss, tr_acc, va_loss, va_acc)):
            history[key].append(value)
        print(f"epoch {epoch:2d}  loss {tr_loss:.4f}  acc {tr_acc:.4f}  "
              f"val_loss {va_loss:.4f}  val_acc {va_acc:.4f}  "
              f"({time.time() - start:.0f} s)", flush=True)
        if va_loss < best_loss:
            best_loss, bad_epochs = va_loss, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad_epochs += 1
            if bad_epochs >= exp.patience:
                print(f"Early stopping after {epoch} epochs.", flush=True)
                break
    train_time = time.time() - start

    model.load_state_dict(best_state)
    test_loss, _, y_true, y_pred = _run_epoch(model, loaders["test"], device, desc="test")

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / "model.pt")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return write_artifacts(
        out_dir, exp, history, y_true, y_pred, label_names,
        extra={
            "framework": "pytorch",
            "checkpoint": exp.checkpoint,
            "test_loss": float(test_loss),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "trainable_parameters": int(trainable),
            "train_time_s": round(train_time, 1),
            "n_examples": {s: len(e) for s, e in splits.items()},
        },
    )


def load_classifier(out_dir: Path, exp: PretrainedExperiment, num_classes: int, device):
    model = SpeechClassifier(exp.checkpoint, num_classes, exp.unfrozen_layers)
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu"))
    return model.to(device).eval()
