"""Make the figures and extra numbers for the technical report (report/figs/).

    python scripts/report_figures.py

Needs the local data (data/raw, data/processed) and the evaluated runs
(runs/carbonx_h24/eval, runs/wavenet_c16/eval).
"""
from __future__ import annotations

import json
from pathlib import Path

import _path  # noqa: F401  (puts src/ on the path)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from pedalcap.audio import load_mono, measure_drift

ROOT = _path.ROOT
SR = 48000
OUT = ROOT / "report" / "figs"
RUNS = {"LSTM": ROOT / "runs/carbonx_h24", "WaveNet": ROOT / "runs/wavenet_c16"}
COL = {"Real pedal": "#222222", "LSTM": "#1f77b4", "WaveNet": "#d62728", "Dry input": "#9a9a9a"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False})
W = 3.4  # single IEEE column, inches


def esr(p, t):
    return float(np.sum((t - p) ** 2) / np.sum(t ** 2))


def pre(x, c=0.85):
    return np.concatenate([x[:1], x[1:] - c * x[:-1]])


def fig_alignment(stats):
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for dry_path in sorted((ROOT / "data/raw").glob("take*_dry.wav")):
        name = dry_path.name[:-8]
        dry, _ = load_mono(str(dry_path), SR)
        wet, _ = load_mono(str(dry_path.with_name(name + "_wet.wav")), SR)
        rep = measure_drift(dry, wet, SR)
        c, lag, ok = np.array(rep.centers) / SR, np.array(rep.lags, float), np.array(rep.inliers)
        rel = lag - rep.offset
        line = ax.plot(c[ok], rel[ok], "o", ms=2.5, label=name.split("_")[1])[0]
        t = np.array([c.min(), c.max()])
        ax.plot(t, rep.slope * t * SR, "-", lw=0.8, color=line.get_color())
        if (~ok).any():
            ax.plot(c[~ok], rel[~ok], "x", ms=3, color=line.get_color())
        stats["alignment"].append({"take": name, "offset": round(rep.offset, 1),
                                   "drift_ppm": round(rep.slope * 1e6, 1),
                                   "inliers": f"{sum(rep.inliers)}/{len(rep.inliers)}"})
    ax.set(xlabel="Time in take (s)", ylabel="Lag − offset (samples)")
    ax.set_ylim(-4, 16)
    ax.legend(ncol=4, loc="upper left", frameon=False, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "alignment.pdf")


def fig_training():
    fig, ax = plt.subplots(figsize=(W, 1.8))
    for name, run in RUNS.items():
        h = json.loads((run / "history.json").read_text())
        ep = [r["epoch"] for r in h]
        ax.semilogy(ep, [r["val_esr"] for r in h], color=COL[name], lw=1, label=f"{name} (val ESR)")
        ax.semilogy(ep, [r["train_loss"] for r in h], color=COL[name], lw=0.7, ls=":",
                    label=f"{name} (train loss*)")
    ax.set(xlabel="Epoch", ylabel="ESR / loss (log scale)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "training.pdf")


def load_test():
    ev = RUNS["LSTM"] / "eval"
    x, _ = load_mono(str(ev / "test_input.wav"), SR)
    y, _ = load_mono(str(ev / "test_target.wav"), SR)
    preds = {n: load_mono(str(r / "eval/test_model.wav"), SR)[0] for n, r in RUNS.items()}
    return x, y, preds


def fig_waveform(x, y, preds):
    # loudest 10 s block (same one as examples/), then a 12 ms window inside it with a big note
    n, hop = 10 * SR, SR
    i0 = int(np.argmax([np.sum(y[i:i + n] ** 2) for i in range(0, len(y) - n, hop)])) * hop
    win = int(0.012 * SR)
    seg = y[i0:i0 + n]
    env = np.convolve(seg ** 2, np.ones(win), "valid")
    s = i0 + int(np.argmax(env))
    t = np.arange(win) / SR * 1000
    fig, axs = plt.subplots(2, 1, figsize=(W, 2.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax = axs[0]
    xs = x[s:s + win]
    ax.plot(t, xs / np.max(np.abs(xs)) * np.max(np.abs(y[s:s + win])), color=COL["Dry input"], lw=0.8,
            label="Dry (scaled)")
    ax.plot(t, y[s:s + win], color=COL["Real pedal"], lw=1.6, label="Real pedal")
    for k, p in preds.items():
        ax.plot(t, p[s:s + win], color=COL[k], lw=0.8, ls="--" if k == "LSTM" else "-.", label=k)
    ax.set_ylabel("Amplitude")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5,
              columnspacing=0.8)
    for k, p in preds.items():
        axs[1].plot(t, p[s:s + win] - y[s:s + win], color=COL[k], lw=0.8, label=f"{k} error")
    axs[1].set(xlabel="Time (ms)", ylabel="Error")
    axs[1].set_ylim(np.array(axs[0].get_ylim()) / 4)
    axs[1].legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "waveform.pdf")


def fig_spectrum(x, y, preds, stats):
    nper = 8192
    f, Py = welch(y, SR, nperseg=nper)
    _, Px = welch(x, SR, nperseg=nper)
    fig, ax = plt.subplots(figsize=(W, 2.0))
    ref = Py.max()
    ax.semilogx(f[1:], 10 * np.log10(Px[1:] / ref), color=COL["Dry input"], lw=0.8, label="Dry input")
    ax.semilogx(f[1:], 10 * np.log10(Py[1:] / ref), color=COL["Real pedal"], lw=1.2, label="Real pedal")
    for k, p in preds.items():
        _, Pe = welch(p - y, SR, nperseg=nper)
        ax.semilogx(f[1:], 10 * np.log10(Pe[1:] / ref), color=COL[k], lw=0.8, label=f"{k} error")
        # error-to-signal ratio per octave band
        bands = {}
        for lo in [31.25 * 2 ** i for i in range(10)]:
            m = (f >= lo) & (f < 2 * lo)
            bands[f"{int(lo)}-{int(2 * lo)}"] = round(10 * np.log10(Pe[m].sum() / Py[m].sum()), 1)
        stats["band_esr_db"][k] = bands
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (dB)", xlim=(20, 24000), ylim=(-110, 5))
    ax.legend(frameon=False, ncol=2, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "spectrum.pdf")


def per_take(x, y, preds, stats):
    rep = json.loads((ROOT / "data/processed/report.json").read_text())
    gap, s = int(0.2 * SR), 0
    for t in rep["takes"]:
        total = int(round(t["seconds"] * SR))
        n = total - int(total * 0.9)  # matches prepare_data.py's split
        seg = slice(s, s + n)
        stats["per_take"].append({"take": t["take"], "seconds": round(n / SR, 1),
                                  "wet_rms_dbfs": round(10 * np.log10(np.mean(y[seg] ** 2)), 1),
                                  **{k: round(esr(p[seg], y[seg]), 5) for k, p in preds.items()}})
        s += n + gap


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {"alignment": [], "per_take": [], "band_esr_db": {}}
    fig_alignment(stats)
    fig_training()
    x, y, preds = load_test()
    fig_waveform(x, y, preds)
    fig_spectrum(x, y, preds, stats)
    per_take(x, y, preds, stats)
    stats["overall"] = {k: {"esr": round(esr(p, y), 5), "esr_pre": round(esr(pre(p), pre(y)), 5)}
                        for k, p in preds.items()}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1, default=float))
    print(json.dumps(stats, indent=1, default=float))


if __name__ == "__main__":
    main()
