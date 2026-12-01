"""Audio helpers: loading, saving, and lining up dry/wet recordings.

The model learns   wet[n] = f(dry[n], dry[n-1], ...)   so dry and wet must line up
sample-for-sample. Our recordings come from two different ToneX One devices, so they
can have (a) a fixed offset between them and (b) a slow clock drift. This module
measures both and fixes them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import soundfile as sf


def load_mono(path: str, expected_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load a wav file as float32 mono (first channel if it is stereo)."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if expected_sr is not None and sr != expected_sr:
        raise ValueError(f"{path}: sample rate {sr} Hz, expected {expected_sr} Hz")
    return x[:, 0].copy(), sr


def save_wav(path: str, x: np.ndarray, sr: int) -> None:
    sf.write(path, np.asarray(x, dtype=np.float32), sr, subtype="FLOAT")


def db(x: float) -> float:
    return 20.0 * np.log10(max(float(x), 1e-12))


def peak_db(x: np.ndarray) -> float:
    return db(np.max(np.abs(x))) if len(x) else -240.0


def rms_db(x: np.ndarray) -> float:
    return db(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else -240.0


# --------------------------------------------------------------------------- alignment
def estimate_lag(dry: np.ndarray, wet: np.ndarray, max_lag: int = 48000, sr: int = 48000,
                 band: tuple = (60.0, 4000.0)) -> tuple[int, float]:
    """Return (lag, score) such that wet[n] best matches dry[n - lag].

    Uses GCC-PHAT (cross-correlation with the magnitudes thrown away, so only phase/timing
    is compared). An overdrive changes the waveform shape a lot but keeps the timing of
    the notes, and PHAT gives a much sharper, more reliable peak than plain correlation
    on distorted signals. `score` is the plain normalised correlation at that lag (0..1);
    below ~0.2 means "don't trust it".
    """
    n = min(len(dry), len(wet))
    a = dry[:n].astype(np.float64) - np.mean(dry[:n])
    b = wet[:n].astype(np.float64) - np.mean(wet[:n])
    nfft = 1 << (2 * n - 1).bit_length()
    A, B = np.fft.rfft(a, nfft), np.fft.rfft(b, nfft)
    R = B * np.conj(A)
    f = np.fft.rfftfreq(nfft, 1 / sr)
    R = np.where((f >= band[0]) & (f <= band[1]), R / (np.abs(R) + 1e-12), 0)
    c = np.fft.irfft(R, nfft)
    max_lag = min(max_lag, n - 1)
    c = np.concatenate([c[-max_lag:], c[: max_lag + 1]])
    lag = int(np.argmax(np.abs(c))) - max_lag
    if lag >= 0:
        aa, bb = a[: n - lag], b[lag:]
    else:
        aa, bb = a[-lag:], b[: n + lag]
    score = float(abs(np.dot(aa, bb)) / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-12))
    return lag, score


@dataclass
class DriftReport:
    centers: list  # sample index of each analysed chunk
    lags: list  # lag measured in that chunk
    inliers: list  # True if that chunk agrees with the fitted line
    slope: float  # extra samples of lag per sample of audio (clock drift)
    offset: float  # lag at the start of the file

    @property
    def drift_samples_over_file(self) -> float:
        if not self.centers:
            return 0.0
        return self.slope * (self.centers[-1] - self.centers[0])


def _robust_line(x: np.ndarray, y: np.ndarray, tol: float = 2.0):
    """RANSAC-style: try the line through every pair of points, keep the one most points
    agree with (within `tol` samples), then least-squares fit on those points."""
    best = np.abs(y - np.median(y)) <= tol  # candidate: flat line (no drift)
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            m = (y[j] - y[i]) / (x[j] - x[i])
            inl = np.abs(y - (y[i] + m * (x - x[i]))) <= tol
            if inl.sum() > best.sum():
                best = inl
    if best.sum() >= 2 and np.ptp(x[best]) > 0:
        slope, offset = np.polyfit(x[best], y[best], 1)
    else:
        slope, offset = 0.0, float(np.median(y[best] if best.any() else y))
    return float(slope), float(offset), best


def measure_drift(dry: np.ndarray, wet: np.ndarray, sr: int, chunk_s: float = 4.0,
                  n_chunks: int = 24, max_lag: int = 48000, min_score: float = 0.1) -> DriftReport:
    """Measure the lag in many chunks across the file and robustly fit a straight line.

    A flat line = no drift (good). A sloped line = the two devices' clocks disagree.
    Chunks that disagree with the line (silence, ambiguous notes) are ignored.
    """
    n = min(len(dry), len(wet))
    chunk = min(int(chunk_s * sr), n)
    starts = np.linspace(0, max(n - chunk, 0), n_chunks).astype(int)
    centers, lags = [], []
    for s in np.unique(starts):
        d, w = dry[s:s + chunk], wet[s:s + chunk]
        if rms_db(d) < -50:  # silence, nothing to correlate
            continue
        lag, score = estimate_lag(d, w, max_lag=max_lag, sr=sr)
        if score >= min_score:
            centers.append(int(s + chunk // 2))
            lags.append(lag)
    if not centers:
        raise RuntimeError("Could not find any loud chunk where dry and wet correlate. "
                           "Check that both channels actually contain your playing.")
    slope, offset, inl = _robust_line(np.array(centers, float), np.array(lags, float))
    if inl.sum() < max(3, 0.4 * len(centers)):
        print(f"  WARNING: only {inl.sum()}/{len(centers)} chunks agree on the alignment; "
              "check alignment.png and consider re-recording this take.")
    return DriftReport(centers, lags, inl.tolist(), slope, offset)


def apply_alignment(dry: np.ndarray, wet: np.ndarray, report: DriftReport,
                    max_drift_samples: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Shift (and if needed, stretch) `wet` so that wet[n] lines up with dry[n]."""
    lag0 = int(round(report.offset))
    if abs(report.drift_samples_over_file) > max_drift_samples:
        # Clock drift: resample wet onto dry's clock. lag(t) = offset + slope * t,
        # so the wet sample that belongs to dry sample t is at t + lag(t).
        t = np.arange(len(dry), dtype=np.float64)
        src = t + report.offset + report.slope * t
        valid = (src >= 0) & (src <= len(wet) - 1)
        wet_fixed = np.interp(src[valid], np.arange(len(wet)), wet).astype(np.float32)
        return dry[valid], wet_fixed
    if lag0 >= 0:
        wet = wet[lag0:]
    else:
        dry = dry[-lag0:]
    n = min(len(dry), len(wet))
    return dry[:n], wet[:n]


def trim_silence(dry: np.ndarray, wet: np.ndarray, sr: int, thresh_db: float = -55.0,
                 pad_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Cut leading/trailing silence (based on the dry signal)."""
    win = int(0.05 * sr)
    if len(dry) < win:
        return dry, wet
    env = np.sqrt(np.convolve(dry.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    loud = np.where(env > 10 ** (thresh_db / 20))[0]
    if len(loud) == 0:
        return dry, wet
    pad = int(pad_s * sr)
    a, b = max(loud[0] - pad, 0), min(loud[-1] + pad, len(dry))
    return dry[a:b], wet[a:b]
