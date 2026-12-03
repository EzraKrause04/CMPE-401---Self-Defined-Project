"""Evaluate a trained model on the held-out test audio and make report-ready plots + audio.

    python -m pedalcap.evaluate --run runs/carbonx --data data/processed

Writes to <run>/eval/:
  metrics.json             test ESR (lower is better), model size, real-time speed
  test_input.wav           dry guitar
  test_target.wav          the real Carbon X
  test_model.wav           your model         <- A/B these two by ear
  training_curve.png, waveform.png, spectrum.png
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import signal  # noqa: E402

from .audio import save_wav  # noqa: E402
from .data import load_split  # noqa: E402
from .model import load_checkpoint  # noqa: E402


def esr_np(pred, target):
    return float(np.sum((target - pred) ** 2) / (np.sum(target ** 2) + 1e-12))


def realtime_factor(model, sr, block=128, seconds=5.0) -> float:
    """How many seconds of audio we can process per second, block-by-block on 1 CPU thread
    (like a plugin would). > 1 means it can run live; the bigger the better."""
    torch.set_num_threads(1)
    model.eval().cpu()
    x = torch.zeros(1, block, 1)
    state, n = model.initial_state(), int(seconds * sr / block)
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(n):
            _, state = model(x, state)
        dt = time.perf_counter() - t0
    return (n * block / sr) / dt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/carbonx")
    p.add_argument("--data", default="data/processed")
    p.add_argument("--split", default="test")
    p.add_argument("--checkpoint", default="best.pt")
    a = p.parse_args(argv)
    run = Path(a.run)
    out = run / "eval"
    out.mkdir(exist_ok=True)

    model, ck = load_checkpoint(run / a.checkpoint)
    sr = ck["sample_rate"]
    x, y = load_split(a.data, a.split, sr)
    pred = model.process(x)
    skip = 1000  # ignore the very first warm-up samples
    pre = lambda s: signal.lfilter([1, -0.85], [1], s)  # noqa: E731
    metrics = {
        "split": a.split, "seconds": round(len(x) / sr, 1),
        "esr": esr_np(pred[skip:], y[skip:]),
        "esr_pre_emphasis": esr_np(pre(pred)[skip:], pre(y)[skip:]),
        "esr_if_model_output_dry": esr_np(x[skip:], y[skip:]),  # sanity baseline
        "arch": model.arch, "params": model.n_params(), **model.config,
        "realtime_factor_cpu_1thread": round(realtime_factor(model, sr), 1),
    }
    if (run / "history.json").exists():
        h = json.loads((run / "history.json").read_text())
        metrics["epochs"] = len(h)
        metrics["train_minutes"] = round(sum(r["seconds"] for r in h) / 60, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    save_wav(str(out / f"{a.split}_input.wav"), x, sr)
    save_wav(str(out / f"{a.split}_target.wav"), y, sr)
    save_wav(str(out / f"{a.split}_model.wav"), pred, sr)

    # Training curve
    hist_path = run / "history.json"
    if hist_path.exists():
        h = json.loads(hist_path.read_text())
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.semilogy([r["epoch"] for r in h], [r["train_loss"] for r in h], label="train loss")
        ax.semilogy([r["epoch"] for r in h], [r["val_loss"] for r in h], label="validation loss")
        ax.set(xlabel="epoch", ylabel="loss (pre-emphasised ESR + DC)", title="Training curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "training_curve.png", dpi=130)

    # Waveform zoom around the loudest moment
    i = int(np.argmax(np.abs(y)))
    w = int(0.015 * sr)
    s = slice(max(i - w, 0), i + w)
    t = np.arange(s.start, s.start + len(y[s])) / sr * 1000
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(t, x[s], color="0.7", lw=1, label="dry input")
    ax.plot(t, y[s], lw=1.6, label="real pedal")
    ax.plot(t, pred[s], "--", lw=1.4, label="model")
    ax.set(xlabel="time (ms)", ylabel="amplitude", title=f"Waveform (test ESR = {metrics['esr']:.4f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "waveform.png", dpi=130)

    # Spectrum
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for sig, lab, st in ((x, "dry input", ":"), (y, "real pedal", "-"), (pred, "model", "--")):
        f, pxx = signal.welch(sig, sr, nperseg=8192)
        ax.semilogx(f[1:], 10 * np.log10(pxx[1:] + 1e-20), st, label=lab)
    ax.set(xlim=(30, sr / 2), xlabel="frequency (Hz)", ylabel="power (dB)", title="Average spectrum")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=130)
    print(f"Wrote {out}")
    return metrics


if __name__ == "__main__":
    main()
