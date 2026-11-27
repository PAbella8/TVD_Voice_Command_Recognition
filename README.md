# Voice Command Recognition

Keyword spotting on the [Speech Commands](https://arxiv.org/abs/1804.03209) dataset: classify one-second audio clips into 30 spoken words plus background noise. The project compares hand-crafted time-frequency features, three neural architectures trained from scratch, and two self-supervised speech encoders, all evaluated on a **speaker-independent** test set.

It started as our entry to a Kaggle competition organized for the TVD course at university, and was later refactored into a reproducible codebase and retrained.

<!-- TODO after retraining: replace with assets/results.png -->
<!-- ![Test accuracy per model](assets/results.png) -->

## Highlights

- **Feature study.** Linear spectrogram vs. log-Mel vs. MFCC, using the same CNN.
- **Architectures.** CNN, convolutional-recurrent networks (LSTM / GRU, uni- and bidirectional), and a Transformer encoder with SpecAugment.
- **Transfer learning.** Fine-tuning of wav2vec 2.0 and HuBERT with a shared recipe: the top layers are unfrozen, the head uses mean+max pooling, and the encoder and head have different learning rates.
- **Sound evaluation.** We use the official speaker-disjoint splits instead of a random per-file split. With a random split, held-out clips mostly come from speakers already seen in training, which inflates the accuracy (see [notebook 01](notebooks/01_data_and_features.ipynb)).
- **Reproducible.** Every experiment is defined by name in [`src/experiments.py`](src/experiments.py) and runs with a single command, locally or on a free Kaggle GPU.

## Results

<!-- TODO after retraining: paste assets/results.md here -->
*Results will be filled in after the retraining run.*

## Dataset

[Speech Commands v0.01](https://arxiv.org/abs/1804.03209) (Warden, 2018) contains 64,727 one-second, 16 kHz clips recorded by 1,881 speakers:

- **20 core words:** `yes`, `no`, `up`, `down`, `left`, `right`, `on`, `off`, `stop`, `go`, and the digits `zero` to `nine`.
- **10 auxiliary words:** `bed`, `bird`, `cat`, `dog`, `happy`, `house`, `marvin`, `sheila`, `tree`, `wow`.
- **`_background_noise_`:** six long recordings, which we cut into one-second chunks.

| Split | Source |
|---|---|
| train | every clip not listed below |
| validation | `validation_list.txt` |
| test | `testing_list.txt` |

> **About the original competition.** The course leaderboard scored a held-out half of a *random* 80/20 split (`audio_dataset_from_directory(seed=0)`), so speakers were shared between training and test. The numbers in this README come from the speaker-disjoint split instead. They are not directly comparable with the leaderboard, but they are a more honest estimate of accuracy on new voices.

## Method

```
waveform (16 000 samples)
   └─ STFT (16 ms window, 8 ms hop) ─┬─ log magnitude ─────────── linear  (124 × 129)
                                     └─ 64 Mel filters ─ log ─┬─ log-Mel (124 × 64)
                                                              └─ DCT ─ MFCC (124 × 20)
```

| Family | Model | Notes |
|---|---|---|
| CNN | `cnn_baseline` | Small CNN from the TensorFlow tutorial (reference point) |
| CNN | `cnn` | 2 conv blocks + BatchNorm, dropout, L2; input resized to 32×32 |
| CRNN | `crnn` | 2 conv blocks at full resolution → (Bi)LSTM / (Bi)GRU over 31 time steps |
| Transformer | `transformer` | Linear projection of Mel frames → 4 pre-norm encoder blocks; SpecAugment |
| Pretrained | wav2vec 2.0 / HuBERT Base | Raw waveform in; top 2 Transformer layers fine-tuned (PyTorch) |

All models are trained with early stopping on validation loss. The Keras models also reduce the learning rate when validation loss plateaus.

## Repository structure

```
├── src/
│   ├── config.py        # audio / STFT constants, seeding
│   ├── data.py          # dataset indexing, speaker-independent splits, WAV loading
│   ├── features.py      # linear, log-Mel and MFCC features (tf.signal)
│   ├── models.py        # Keras models and custom layers
│   ├── pretrained.py    # wav2vec 2.0 / HuBERT fine-tuning (PyTorch)
│   ├── experiments.py   # every experiment, by name
│   ├── train.py         # CLI: train + evaluate + save artifacts
│   ├── evaluation.py    # metrics, curves, confusion matrices
│   ├── report.py        # aggregate results into a table and a chart
│   ├── package.py       # zip results / best model for download
│   └── predict.py       # classify your own WAV files
├── notebooks/
│   ├── 01_data_and_features.ipynb
│   ├── 02_results_analysis.ipynb
│   └── kaggle_runner.ipynb
├── assets/              # figures used in this README
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt

# Data: download the Speech Commands v0.01 archive (or the competition files) into data/
# so that data/.../audio/ and data/.../testing_list.txt exist.

# Quick check on CPU (200 clips per split, 1 epoch)
python -m src.train --experiment cnn_mel --data-dir data --subset 200 --epochs 1

# Full training: a single experiment, every Keras model, or everything
python -m src.train --experiment crnn_bilstm_mel --data-dir data
python -m src.train --experiment keras --data-dir data
python -m src.train --experiment all --data-dir data

# Results table and chart
python -m src.report

# Classify your own recordings (16 kHz mono WAV) with a trained model
python -m src.predict --experiment crnn_bilstm_mel --input my_recordings/
```

Each run writes `outputs/<experiment>/` with `metrics.json`, `history.json`, the training curves, the confusion matrix, the test predictions and the trained model.

Training everything needs a GPU. [`notebooks/kaggle_runner.ipynb`](notebooks/kaggle_runner.ipynb) runs the full pipeline on a free Kaggle GPU in a few hours.

## Authors

- [@PAbella8](https://github.com/PAbella8)
- [@marcdelgadogallardo-ship-it](https://github.com/marcdelgadogallardo-ship-it)

The first baseline followed the TensorFlow tutorial [*Simple audio recognition: recognizing keywords*](https://www.tensorflow.org/tutorials/audio/simple_audio).

## References

- P. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, 2018. [arXiv:1804.03209](https://arxiv.org/abs/1804.03209)
- A. Baevski et al., *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*, NeurIPS 2020.
- W.-N. Hsu et al., *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*, 2021.
- D. S. Park et al., *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition*, Interspeech 2019.
