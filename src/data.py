"""Dataset indexing, speaker-independent splits and waveform loading.

Expected layout (Speech Commands v0.01, as distributed in the Kaggle competition):

    <data_root>/
        audio/
            _background_noise_/*.wav   (a few long recordings)
            bed/*.wav
            ...
        validation_list.txt
        testing_list.txt

The official ``validation_list.txt`` / ``testing_list.txt`` files assign every
*speaker* to a single split, so the same voice never appears in both training and
evaluation data. A random per-file split (what ``audio_dataset_from_directory``
does) leaks speakers across splits and inflates the reported accuracy.

The long background-noise recordings are cut into 1-second chunks so that the
``_background_noise_`` class gets a meaningful number of examples. The last 10 %
of each recording goes to test and the previous 10 % to validation.
"""

from __future__ import annotations

import random
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import BACKGROUND_NOISE_DIR, CLIP_SAMPLES, DEFAULT_SEED

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Example:
    path: str
    offset: int  # first sample of the 1-second window (non-zero only for background noise)
    label: int


def find_data_root(path: str | Path) -> Path:
    """Return the folder that holds ``audio/`` and the split lists.

    Accepts either that folder itself or any parent of it (e.g. the Kaggle
    competition input directory), so the same command works locally and on Kaggle.
    """
    path = Path(path)
    if (path / "audio").is_dir() and (path / "testing_list.txt").is_file():
        return path
    for candidate in sorted(path.rglob("testing_list.txt")):
        if (candidate.parent / "audio").is_dir():
            return candidate.parent
    raise FileNotFoundError(
        f"Could not find 'audio/' and 'testing_list.txt' under {path!s}."
    )


def get_label_names(data_root: Path) -> list[str]:
    """Class names in alphabetical order (same order the competition labels use)."""
    return sorted(p.name for p in (data_root / "audio").iterdir() if p.is_dir())


def _read_list(file: Path) -> set[str]:
    if not file.is_file():
        raise FileNotFoundError(f"Missing split file: {file}")
    return {line.strip() for line in file.read_text().splitlines() if line.strip()}


def _num_frames(path: Path) -> int:
    with wave.open(str(path), "rb") as w:
        return w.getnframes()


def _background_examples(audio_dir: Path, label: int) -> dict[str, list[Example]]:
    splits: dict[str, list[Example]] = {s: [] for s in SPLITS}
    for wav in sorted((audio_dir / BACKGROUND_NOISE_DIR).glob("*.wav")):
        n_chunks = _num_frames(wav) // CLIP_SAMPLES
        n_holdout = max(1, n_chunks // 10)
        for i in range(n_chunks):
            if i >= n_chunks - n_holdout:
                split = "test"
            elif i >= n_chunks - 2 * n_holdout:
                split = "validation"
            else:
                split = "train"
            splits[split].append(Example(str(wav), i * CLIP_SAMPLES, label))
    return splits


def load_splits(
    data_dir: str | Path,
    subset: int | None = None,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, list[Example]], list[str]]:
    """Index the dataset and return ``({split: [Example, ...]}, label_names)``.

    ``subset`` keeps at most that many random examples per split, which is useful
    for quick smoke tests on a laptop.
    """
    root = find_data_root(data_dir)
    audio_dir = root / "audio"
    label_names = get_label_names(root)
    validation = _read_list(root / "validation_list.txt")
    testing = _read_list(root / "testing_list.txt")

    splits: dict[str, list[Example]] = {s: [] for s in SPLITS}
    for label, name in enumerate(label_names):
        if name == BACKGROUND_NOISE_DIR:
            for split, examples in _background_examples(audio_dir, label).items():
                splits[split].extend(examples)
            continue
        for wav in sorted((audio_dir / name).glob("*.wav")):
            rel = f"{name}/{wav.name}"
            split = "test" if rel in testing else "validation" if rel in validation else "train"
            splits[split].append(Example(str(wav), 0, label))

    rng = random.Random(seed)
    for split in SPLITS:
        rng.shuffle(splits[split])
        if subset is not None:
            splits[split] = splits[split][:subset]
    return splits, label_names


def speaker_id(path: str) -> str:
    """Speaker hash encoded in the file name, e.g. ``0a7c2a8d_nohash_0.wav`` -> ``0a7c2a8d``."""
    return Path(path).name.split("_nohash_")[0]


# --------------------------------------------------------------------------- #
# Framework-specific loaders
# --------------------------------------------------------------------------- #


def read_waveform(path: str, offset: int = 0) -> np.ndarray:
    """Read a 16-bit mono WAV window as float32 in [-1, 1], padded to 1 second."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"Expected 16-bit mono PCM: {path}")
        w.setpos(offset)
        raw = w.readframes(CLIP_SAMPLES)
    audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if audio.shape[0] < CLIP_SAMPLES:
        audio = np.pad(audio, (0, CLIP_SAMPLES - audio.shape[0]))
    return audio


def tf_waveform_dataset(examples: list[Example]):
    """Unbatched ``tf.data.Dataset`` of ``(waveform[16000], label)`` pairs."""
    import tensorflow as tf

    paths = [e.path for e in examples]
    offsets = [e.offset for e in examples]
    labels = [e.label for e in examples]

    def load(path, offset, label):
        audio, _ = tf.audio.decode_wav(tf.io.read_file(path), desired_channels=1)
        audio = tf.squeeze(audio, axis=-1)[offset : offset + CLIP_SAMPLES]
        audio = tf.pad(audio, [[0, CLIP_SAMPLES - tf.shape(audio)[0]]])
        return tf.ensure_shape(audio, [CLIP_SAMPLES]), label

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, tf.constant(offsets, tf.int32), tf.constant(labels, tf.int32))
    )
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
