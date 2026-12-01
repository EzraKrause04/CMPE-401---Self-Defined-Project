"""Turns the long train/val/test wav files into batches of short segments."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .audio import load_mono


def load_split(data_dir: str | Path, split: str, sr: int = 48000):
    d = Path(data_dir)
    x, _ = load_mono(str(d / f"{split}_input.wav"), sr)
    y, _ = load_mono(str(d / f"{split}_target.wav"), sr)
    n = min(len(x), len(y))
    return x[:n], y[:n]


def to_segments(x: np.ndarray, y: np.ndarray, seg_len: int, offset: int = 0):
    """Cut into non-overlapping (num_segments, seg_len, 1) tensors."""
    x, y = x[offset:], y[offset:]
    n = len(x) // seg_len
    xs = torch.from_numpy(x[: n * seg_len].reshape(n, seg_len, 1).copy())
    ys = torch.from_numpy(y[: n * seg_len].reshape(n, seg_len, 1).copy())
    return xs, ys


def epoch_batches(x: np.ndarray, y: np.ndarray, seg_len: int, batch_size: int, rng: np.random.Generator):
    """A fresh shuffle every epoch, with a random start offset so segment edges move around."""
    xs, ys = to_segments(x, y, seg_len, offset=int(rng.integers(0, seg_len)))
    order = torch.from_numpy(rng.permutation(len(xs)))
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        yield xs[idx], ys[idx]
