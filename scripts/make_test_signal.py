"""(Optional) Generate a test signal to re-amp through the pedal.

Your own playing is the main training data. This adds sweeps, noise and synthetic
plucks at many levels, which covers frequencies/levels you might not play, and makes a
nice "same input every time" benchmark for the report.

    python scripts/make_test_signal.py --out data/test_signal.wav --peak 0.5

--peak should roughly match the peak level your guitar hits in `record.py monitor`
(as a linear value: -6 dBFS = 0.5, -12 dBFS = 0.25).
"""
import argparse

import _path  # noqa: F401
import numpy as np
from scipy import signal

from pedalcap.audio import save_wav


def log_sweep(sr, secs, f0=30.0, f1=12000.0):
    t = np.arange(int(sr * secs)) / sr
    k = np.log(f1 / f0)
    return np.sin(2 * np.pi * f0 * secs / k * (np.exp(t / secs * k) - 1))


def pluck(sr, f0, secs, rng):
    """A crude plucked-string tone: harmonics with faster decay up high."""
    t = np.arange(int(sr * secs)) / sr
    y = np.zeros_like(t)
    for h in range(1, 16):
        f = f0 * h
        if f > sr / 2.5:
            break
        y += rng.uniform(0.3, 1.0) / h * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) \
            * np.exp(-t * (1.5 + 0.6 * h))
    return y / (np.abs(y).max() + 1e-9)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/test_signal.wav")
    p.add_argument("--sr", type=int, default=48000)
    p.add_argument("--peak", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sr, rng = a.sr, np.random.default_rng(a.seed)
    gap = np.zeros(int(0.5 * sr))
    parts = [gap]
    levels = [0.05, 0.15, 0.4, 1.0]
    for lv in levels:  # sweeps at 4 levels
        parts += [lv * log_sweep(sr, 5.0), gap]
    b, a_ = signal.butter(4, 6000, fs=sr)
    for lv in levels:  # band-limited noise at 4 levels
        n = signal.lfilter(b, a_, rng.standard_normal(int(3 * sr)))
        parts += [lv * n / np.abs(n).max(), gap]
    t = np.arange(int(6 * sr)) / sr  # slow volume swell on an A note
    parts += [np.linspace(0, 1, len(t)) * np.sin(2 * np.pi * 220 * t), gap]
    notes = 82.41 * 2 ** (np.arange(0, 40) / 12)  # E2 .. G5
    for _ in range(120):  # 120 random plucks / two-note "chords"
        secs = rng.uniform(0.3, 1.2)
        y = pluck(sr, rng.choice(notes), secs, rng)
        if rng.random() < 0.4:
            y = y + pluck(sr, rng.choice(notes), secs, rng)
        parts.append(rng.uniform(0.05, 1.0) * y / (np.abs(y).max() + 1e-9))
    parts.append(gap)
    x = np.concatenate(parts)
    x = a.peak * x / np.abs(x).max()
    save_wav(a.out, x, sr)
    print(f"Wrote {a.out}: {len(x) / sr:.1f}s, peak {a.peak}")


if __name__ == "__main__":
    main()
