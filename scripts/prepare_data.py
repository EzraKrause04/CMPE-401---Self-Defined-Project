"""Step 3: line up every dry/wet pair in data/raw and build train/val/test sets.

    python scripts/prepare_data.py

For every data/raw/<name>_dry.wav + <name>_wet.wav it:
  1. measures the time offset between dry and wet (and any clock drift between
     the two ToneX Ones) and fixes it,
  2. trims silence at the start/end,
  3. splits each take by time: first 80% -> train, next 10% -> val, last 10% -> test.

Output: data/processed/{train,val,test}_{input,target}.wav + report.json + alignment.png
Upload the data/processed folder to Google Drive for training.
"""
import argparse
import json

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pedalcap.audio import (apply_alignment, estimate_lag, load_mono, measure_drift,  # noqa: E402
                            peak_db, rms_db, save_wav, trim_silence)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(_path.ROOT / "data" / "raw"))
    p.add_argument("--out", default=str(_path.ROOT / "data" / "processed"))
    p.add_argument("--sr", type=int, default=48000)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--only", nargs="*", help="only use these take names")
    a = p.parse_args()

    from pathlib import Path
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = sorted(raw.glob("*_dry.wav"))
    if a.only:
        pairs = [d for d in pairs if d.name[:-8] in a.only]
    if not pairs:
        raise SystemExit(f"No *_dry.wav files in {raw}")

    splits = {k: ([], []) for k in ("train", "val", "test")}
    gap = np.zeros(int(0.2 * a.sr), dtype=np.float32)
    report = {"sample_rate": a.sr, "takes": []}
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for dry_path in pairs:
        name = dry_path.name[: -len("_dry.wav")]
        wet_path = raw / f"{name}_wet.wav"
        if not wet_path.exists():
            print(f"skip {name}: no {wet_path.name}")
            continue
        dry, _ = load_mono(str(dry_path), a.sr)
        wet, _ = load_mono(str(wet_path), a.sr)
        rep = measure_drift(dry, wet, a.sr)
        dry, wet = apply_alignment(dry, wet, rep)
        lag_after, score_after = estimate_lag(dry[: 30 * a.sr], wet[: 30 * a.sr], max_lag=2000, sr=a.sr)
        dry, wet = trim_silence(dry, wet, a.sr)
        n = len(dry)
        i1, i2 = int(n * (1 - a.val - a.test)), int(n * (1 - a.test))
        for k, (s, e) in {"train": (0, i1), "val": (i1, i2), "test": (i2, n)}.items():
            splits[k][0].extend([dry[s:e], gap])
            splits[k][1].extend([wet[s:e], gap])
        info = {
            "take": name, "seconds": round(n / a.sr, 1),
            "offset_samples": round(rep.offset, 2),
            "drift_samples_over_take": round(rep.drift_samples_over_file, 2),
            "chunks_agreeing": f"{sum(rep.inliers)}/{len(rep.inliers)}",
            "residual_lag_after_fix": lag_after, "match_score": round(score_after, 3),
            "dry_peak_dbfs": round(peak_db(dry), 1), "wet_peak_dbfs": round(peak_db(wet), 1),
            "dry_rms_dbfs": round(rms_db(dry), 1), "wet_rms_dbfs": round(rms_db(wet), 1),
        }
        report["takes"].append(info)
        print(json.dumps(info))
        if abs(lag_after) > 3:
            print(f"  WARNING: {name} still off by {lag_after} samples after alignment")
        if score_after < 0.2:
            print(f"  WARNING: {name} dry/wet barely correlate - wrong channels?")
        if max(info["dry_peak_dbfs"], info["wet_peak_dbfs"]) > -0.3:
            print(f"  WARNING: {name} is clipping")
        c, l, ok = np.array(rep.centers) / a.sr, np.array(rep.lags), np.array(rep.inliers)
        line = ax.plot(c[ok], l[ok], "o-", label=name)[0]
        ax.plot(c[~ok], l[~ok], "x", color=line.get_color(), label=f"{name} (ignored)")

    for k, (xs, ys) in splits.items():
        x, y = np.concatenate(xs), np.concatenate(ys)
        save_wav(str(out / f"{k}_input.wav"), x, a.sr)
        save_wav(str(out / f"{k}_target.wav"), y, a.sr)
        report[f"{k}_seconds"] = round(len(x) / a.sr, 1)
        print(f"{k}: {len(x) / a.sr:.1f}s")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    ax.set(xlabel="time in take (s)", ylabel="wet lag vs dry (samples)",
           title="Dry/wet offset across each take (flat line = no clock drift)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "alignment.png", dpi=130)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
