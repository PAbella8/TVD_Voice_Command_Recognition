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
