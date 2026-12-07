| Model | Weights | Test ESR | Test ESR (pre-emph.) | Real-time speed (1 CPU thread) | Epochs | Train time* |
|---|---|---|---|---|---|---|
| LSTM (RNN) | 2,617 | 0.0014 | 0.0053 | 3.9x | 190 | 110.4 min |
| WaveNet (dilated CNN) | 42,289 | 0.0013 | 0.0044 | 2.2x | 133 | 24.8 min |

Baseline (output = dry input): ESR 1.169. Test set: 49.9 s of held-out playing.
*Training time depends on the machine each model was trained on (see report).
