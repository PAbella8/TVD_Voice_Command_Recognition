# Voice Command Recognition

Keyword spotting on the [Speech Commands](https://arxiv.org/abs/1804.03209) dataset: classify one-second audio clips into 30 spoken words plus background noise. The project compares hand-crafted time-frequency features, three neural architectures trained from scratch, and two self-supervised speech encoders, all evaluated on a **speaker-independent** test set.

It started as our entry to a Kaggle competition organized for the TVD course at university, and was later refactored into a reproducible codebase and retrained.

![Test accuracy per model](assets/results.png)

## Highlights

- **Feature study.** Linear spectrogram vs. log-Mel vs. MFCC, using the same CNN.
- **Architectures.** CNN, convolutional-recurrent networks (LSTM / GRU, uni- and bidirectional), and a Transformer encoder with SpecAugment.
- **Transfer learning.** Fine-tuning of wav2vec 2.0 and HuBERT with a shared recipe: the top layers are unfrozen, the head uses mean+max pooling, and the encoder and head have different learning rates.
- **Sound evaluation.** We use the official speaker-disjoint splits instead of a random per-file split. With a random split, 99.9% of held-out clips come from speakers already seen in training, which inflates the accuracy (see [notebook 01](notebooks/01_data_and_features.ipynb)).
- **Reproducible.** Every experiment is defined by name in [`src/experiments.py`](src/experiments.py) and runs with a single command, locally or on a free Kaggle GPU.

## Results

All numbers are on the speaker-independent test split (6,874 clips from speakers never seen in training). Each model was trained once, with seed 42, on a Kaggle T4 GPU.

| Experiment | Family | Description | Test accuracy | Macro-F1 | Parameters | Train time |
|---|---|---|---:|---:|---:|---:|
| `cnn_baseline_linear` | CNN | Tutorial baseline CNN, linear spectrogram | 69.65% | 70.22% | 0.46 M | 1 min |
| `cnn_linear` | CNN | CNN + BatchNorm/dropout/L2, linear spectrogram | 89.44% | 89.90% | 0.55 M | 3 min |
| `cnn_mfcc` | CNN | CNN + BatchNorm/dropout/L2, MFCC | 90.70% | 90.75% | 0.55 M | 3 min |
| `cnn_mel_simple` | CNN | CNN without regularization, log-Mel | 87.47% | 87.60% | 0.32 M | 1 min |
| `cnn_mel` | CNN | CNN + BatchNorm/dropout/L2, log-Mel | 92.06% | 92.31% | 0.55 M | 3 min |
| `crnn_lstm_mel` | CRNN | Conv front-end + LSTM, log-Mel | 95.32% | 95.50% | 0.61 M | 14 min |
| `crnn_gru_mel` | CRNN | Conv front-end + GRU, log-Mel | 95.72% | 95.97% | 0.47 M | 10 min |
| `crnn_bilstm_mel` | CRNN | Conv front-end + BiLSTM, log-Mel | 95.80% | 95.97% | 1.21 M | 14 min |
| `crnn_bigru_mel` | CRNN | Conv front-end + BiGRU, log-Mel | 95.82% | 95.89% | 0.91 M | 14 min |
| `transformer_mel` | Transformer | 4-block pre-norm Transformer + SpecAugment, log-Mel | 95.46% | 95.68% | 0.21 M | 9 min |
| `wav2vec2` | Pretrained | wav2vec 2.0 Base, top 2 layers fine-tuned, mean+max pooling head | 96.25% | 96.03% | 14.22 M trainable | 74 min |
| `hubert` | Pretrained | HuBERT Base, top 2 layers fine-tuned, mean+max pooling head | 97.00% | 96.96% | 14.22 M trainable | 53 min |

Fine-tuned **HuBERT** is the best model: **97.0% accuracy, 206 errors out of 6,874 clips**. The best model trained from scratch, a BiGRU CRNN, reaches 95.8% with 0.9 M parameters. All five recurrent and Transformer models land within half a point of each other.

### What we learned

- **Features: log-Mel > MFCC > linear.** With the same regularized CNN, log-Mel reaches 92.1%, MFCC 90.7% and the linear spectrogram 89.4%. The Mel scale gives the CNN a compact input with the right resolution in the low frequencies. MFCC compresses it further, and the DCT throws away local time-frequency patterns that convolutions can use. The MFCC model also used its whole 50-epoch budget, so it may still be slightly under-trained.
- **Regularization matters.** BatchNorm, dropout and L2 lift the log-Mel CNN from 87.5% to 92.1%. Without them, it stops improving after 12 epochs because it overfits the training speakers.
- **Modelling time beats modelling images.** The CNN resizes the spectrogram to 32×32 and treats it like a picture. Adding a recurrent layer over the full-resolution time axis gains 3 to 4 points. Bidirectional layers and GRU vs. LSTM make little difference: the four CRNNs are within 0.5 points of each other.
- **The Transformer is the most parameter-efficient model.** It reaches 95.5% with only 0.21 M parameters, a quarter of the BiGRU CRNN. SpecAugment does a lot of the work on a dataset this small.
- **Self-supervised pretraining gives the last 1 to 1.2 points.** We fine-tune only the top two layers (14 M of 94 M parameters). HuBERT beats wav2vec 2.0 (97.0% vs. 96.2%) and trains faster. In both, training accuracy stays below validation accuracy because the encoder's time masking and dropout are only active during training. Both models used their whole 15-epoch budget, and validation loss was still slowly improving.

### Where the models fail

![HuBERT confusion matrix](assets/best_confusion_matrix.png)

- **`tree` ↔ `three`** is the main confusion for every model: 26 of HuBERT's 206 errors, and 46 for the log-Mel CNN. The two words differ only in the initial /θ/ vs. /t/, a short, low-energy sound that many speakers blur.
- **`go` / `no` / `down`** are the next weak spot for the spectrogram models (36 `go`↔`no` swaps for the CNN, 8 for the BiGRU). The pretrained encoders mostly solve this: HuBERT makes 3 of these swaps.
- **Background noise** is harder for the spectrogram models (89.7% recall for the BiGRU), but the test set has only 39 noise chunks, so one chunk is worth 2.6 points of recall. HuBERT gets 97.4%.

The errors overlap a lot: 156 of HuBERT's 206 mistakes are also made by wav2vec 2.0. These are mostly clips that are genuinely ambiguous, truncated or noisy, so they set a practical ceiling for this setup.

### Comparison with the original coursework

In the original course notebook, which used a random per-file split, the BiGRU scored 94.8%, the Transformer 95.1%, wav2vec 2.0 96.5% and HuBERT 95.0%. HuBERT was held back by a batching bug that this version fixes. On the harder speaker-independent split, every retrained model matches or beats its earlier score, and the ranking now follows what you would expect from the literature: HuBERT > wav2vec 2.0 > recurrent / Transformer > CNN.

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

![The word "tree" as a waveform and in the three input representations](assets/features.png)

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
