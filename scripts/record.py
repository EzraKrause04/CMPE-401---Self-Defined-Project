"""Record training data: the dry guitar (before the Carbon X) and the wet signal (after).

Three modes:

  monitor   Show live levels of every input channel. Use this first to find out which
            channel is your dry guitar and which is the pedal output, and to set levels.
                python scripts/record.py monitor --device "ToneX Pair"

  live      You play; we record dry + wet at the same time.  Ctrl+C to stop.
                python scripts/record.py live --device "ToneX Pair" --dry-ch 1 --wet-ch 3 --name take01

  reamp     The laptop plays a wav file out to the pedal and records the result.
            (Optional - used for the generated test signal, see make_test_signal.py.)
                python scripts/record.py reamp --device "ToneX Pair" --play data/test_signal.wav \
                    --out-ch 1 --wet-ch 3 --name testsig01

  probe     Record a few seconds from every input channel of one or more devices and print
            levels for each, to work out which channel is dry and which is wet.
                python scripts/record.py probe --devices 0 1 --seconds 10

  live2     Like `live`, but for two separate devices (no Aggregate Device needed).
            prepare_data.py fixes the small start offset and clock drift between them.
                python scripts/record.py live2 --dry-device 0 --dry-ch 1 --wet-device 1 --wet-ch 1 --name take01

Both ToneX Ones show up with the same name, so use their device numbers from
list_devices.py (they can change if you unplug/replug - check again).

Files go to data/raw/<name>_dry.wav and data/raw/<name>_wet.wav.
"""
from __future__ import annotations

import argparse
import queue
import sys
import time

import _path  # noqa: F401
import numpy as np
import sounddevice as sd
import soundfile as sf

from pedalcap.audio import load_mono

RAW = _path.ROOT / "data" / "raw"
CLIP = 0.98  # |sample| above this counts as clipping


def meter(level: float, width: int = 30) -> str:
    dbfs = 20 * np.log10(max(level, 1e-9))
    filled = int(np.clip((dbfs + 60) / 60, 0, 1) * width)
    return "#" * filled + "." * (width - filled) + f" {dbfs:6.1f} dBFS"


def n_inputs(device) -> int:
    return int(sd.query_devices(device, "input")["max_input_channels"])


def cmd_monitor(a):
    ch = n_inputs(a.device)
    peaks = np.zeros(ch)
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(np.abs(indata).max(axis=0))

    print(f"Monitoring {ch} input channels on '{a.device}'. Play something. Ctrl+C to stop.\n")
    with sd.InputStream(device=a.device, channels=ch, samplerate=a.sr, callback=cb):
        try:
            last, first = time.time(), True
            while True:
                peaks = np.maximum(peaks, q.get())
                if time.time() - last > 0.3:
                    lines = [f"ch{i + 1}: {meter(p)}{'  CLIP!' if p > CLIP else ''}"
                             for i, p in enumerate(peaks)]
                    if not first:
                        sys.stdout.write("\x1b[%dA" % ch)  # redraw in place
                    print("\n".join(lines))
                    first = False
                    peaks[:] = 0
                    last = time.time()
        except KeyboardInterrupt:
            print("\nstopped")


def cmd_live(a):
    RAW.mkdir(parents=True, exist_ok=True)
    ch = n_inputs(a.device)
    if max(a.dry_ch, a.wet_ch) > ch:
        sys.exit(f"Device only has {ch} input channels")
    q: queue.Queue = queue.Queue()

    def cb(indata, frames, t, status):
        if status:
            print(f"\n[audio warning] {status}", file=sys.stderr)
        q.put(indata.copy())

    dry_path, wet_path = RAW / f"{a.name}_dry.wav", RAW / f"{a.name}_wet.wav"
    if (dry_path.exists() or wet_path.exists()) and not a.overwrite:
        sys.exit(f"{dry_path.name} already exists; pick another --name or pass --overwrite")
    clipped = {"dry": 0, "wet": 0}
    written = 0
    print(f"Recording '{a.name}'  (dry=ch{a.dry_ch}, wet=ch{a.wet_ch}).  Ctrl+C to stop.")
    with sf.SoundFile(dry_path, "w", a.sr, 1, "FLOAT") as fd, \
         sf.SoundFile(wet_path, "w", a.sr, 1, "FLOAT") as fw, \
         sd.InputStream(device=a.device, channels=ch, samplerate=a.sr, callback=cb):
        t0 = time.time()
        pk = np.zeros(2)
        try:
            while a.seconds is None or time.time() - t0 < a.seconds:
                block = q.get()
                d, w = block[:, a.dry_ch - 1], block[:, a.wet_ch - 1]
                fd.write(d)
                fw.write(w)
                written += len(d)
                clipped["dry"] += int((np.abs(d) > CLIP).sum())
                clipped["wet"] += int((np.abs(w) > CLIP).sum())
                pk = np.maximum(pk, [np.abs(d).max(), np.abs(w).max()])
                if written % (a.sr // 2) < len(d):
                    sys.stdout.write(f"\r{written / a.sr:6.1f}s  dry {meter(pk[0], 15)} | "
                                     f"wet {meter(pk[1], 15)}   ")
                    sys.stdout.flush()
                    pk[:] = 0
        except KeyboardInterrupt:
            pass
    print(f"\nSaved {written / a.sr:.1f}s to {dry_path} and {wet_path}")
    for k, v in clipped.items():
        if v:
            print(f"WARNING: {k} clipped on {v} samples - turn that level down and re-record.")


def cmd_probe(a):
    out_dir = _path.ROOT / "data" / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    bufs = {d: [] for d in a.devices}
    streams = []
    for d in a.devices:
        ch = n_inputs(d)
        streams.append(sd.InputStream(device=d, channels=ch, samplerate=a.sr,
                                      callback=lambda indata, f, t, st, d=d: bufs[d].append(indata.copy())))
    print(f"Recording {a.seconds:.0f}s from devices {a.devices}. Play now!")
    for s_ in streams:
        s_.start()
    time.sleep(a.seconds)
    for s_ in streams:
        s_.stop()
        s_.close()
    print(f"{'device':>6} {'ch':>3} {'peak dBFS':>10} {'rms dBFS':>9} {'crest dB':>9}")
    for d in a.devices:
        x = np.concatenate(bufs[d])
        sf.write(out_dir / f"probe_dev{d}.wav", x, a.sr, subtype="FLOAT")
        for c in range(x.shape[1]):
            pk = np.abs(x[:, c]).max()
            rms = np.sqrt(np.mean(x[:, c].astype(np.float64) ** 2))
            print(f"{d:>6} {c + 1:>3} {20 * np.log10(pk + 1e-12):>10.1f} {20 * np.log10(rms + 1e-12):>9.1f} "
                  f"{20 * np.log10((pk + 1e-12) / (rms + 1e-12)):>9.1f}{'  CLIP!' if pk > CLIP else ''}")
    print(f"Saved to {out_dir}. Dry guitar = high crest (spiky); overdrive = low crest (squashed).")


def cmd_live2(a):
    RAW.mkdir(parents=True, exist_ok=True)
    dry_path, wet_path = RAW / f"{a.name}_dry.wav", RAW / f"{a.name}_wet.wav"
    if (dry_path.exists() or wet_path.exists()) and not a.overwrite:
        sys.exit(f"{dry_path.name} already exists; pick another --name or pass --overwrite")
    qd: queue.Queue = queue.Queue()
    qw: queue.Queue = queue.Queue()
    warn = {"n": 0}

    def make_cb(q, ch):
        def cb(indata, frames, t, status):
            if status:
                warn["n"] += 1
            q.put(indata[:, ch - 1].copy())
        return cb

    sd_dry = sd.InputStream(device=a.dry_device, channels=n_inputs(a.dry_device), samplerate=a.sr,
                            callback=make_cb(qd, a.dry_ch))
    sd_wet = sd.InputStream(device=a.wet_device, channels=n_inputs(a.wet_device), samplerate=a.sr,
                            callback=make_cb(qw, a.wet_ch))
    clipped = {"dry": 0, "wet": 0}
    n = {"dry": 0, "wet": 0}
    pk = np.zeros(2)
    print(f"Recording '{a.name}' (dry = device {a.dry_device} ch{a.dry_ch}, "
          f"wet = device {a.wet_device} ch{a.wet_ch}). Ctrl+C to stop.")
    with sf.SoundFile(dry_path, "w", a.sr, 1, "FLOAT") as fd, \
         sf.SoundFile(wet_path, "w", a.sr, 1, "FLOAT") as fw:
        sd_dry.start()
        sd_wet.start()
        t0, last = time.time(), 0.0
        try:
            while a.seconds is None or time.time() - t0 < a.seconds:
                for key, q, f, i in (("dry", qd, fd, 0), ("wet", qw, fw, 1)):
                    while not q.empty():
                        blk = q.get()
                        f.write(blk)
                        n[key] += len(blk)
                        clipped[key] += int((np.abs(blk) > CLIP).sum())
                        pk[i] = max(pk[i], np.abs(blk).max())
                if time.time() - last > 0.5:
                    sys.stdout.write(f"\r{n['dry'] / a.sr:6.1f}s  dry {meter(pk[0], 15)} | "
                                     f"wet {meter(pk[1], 15)}   ")
                    sys.stdout.flush()
                    pk[:] = 0
                    last = time.time()
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
        finally:
            sd_dry.stop(); sd_wet.stop()
            for key, q, f in (("dry", qd, fd), ("wet", qw, fw)):
                while not q.empty():
                    blk = q.get()
                    f.write(blk)
                    n[key] += len(blk)
            sd_dry.close(); sd_wet.close()
    print(f"\nSaved {n['dry'] / a.sr:.1f}s dry / {n['wet'] / a.sr:.1f}s wet to {dry_path.parent}")
    if warn["n"]:
        print(f"WARNING: {warn['n']} audio buffer glitches - close other apps and re-record if this is large.")
    for k, v in clipped.items():
        if v:
            print(f"WARNING: {k} clipped on {v} samples - turn that level down and re-record.")


def cmd_reamp(a):
    RAW.mkdir(parents=True, exist_ok=True)
    x, sr = load_mono(a.play, expected_sr=a.sr)
    x = x * 10 ** (a.out_gain_db / 20)
    x = np.concatenate([x, np.zeros(a.sr, dtype=np.float32)])  # 1 s tail
    if np.abs(x).max() > 1:
        sys.exit("Output would clip; lower --out-gain-db")
    print(f"Re-amping {a.play} ({len(x) / sr:.1f}s) out ch{a.out_ch}, recording ch{a.wet_ch}...")
    y = sd.playrec(x[:, None], samplerate=sr, device=a.device,
                   input_mapping=[a.wet_ch], output_mapping=[a.out_ch], dtype="float32")
    sd.wait()
    y = y[:, 0]
    sf.write(RAW / f"{a.name}_dry.wav", x, sr, subtype="FLOAT")
    sf.write(RAW / f"{a.name}_wet.wav", y, sr, subtype="FLOAT")
    print(f"Saved. wet peak {20 * np.log10(np.abs(y).max() + 1e-9):.1f} dBFS")
    if np.abs(y).max() > CLIP:
        print("WARNING: wet clipped - lower the Carbon X volume or the ToneX input level.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("monitor", "live", "reamp"):
        s = sub.add_parser(name)
        s.add_argument("--device", required=True, help="device name (or part of it) or index")
        s.add_argument("--sr", type=int, default=48000)
    sub.choices["live"].add_argument("--dry-ch", type=int, required=True)
    sub.choices["live"].add_argument("--wet-ch", type=int, required=True)
    sub.choices["live"].add_argument("--name", required=True)
    sub.choices["live"].add_argument("--seconds", type=float, default=None)
    sub.choices["live"].add_argument("--overwrite", action="store_true")
    sub.choices["reamp"].add_argument("--play", required=True)
    sub.choices["reamp"].add_argument("--out-ch", type=int, required=True)
    sub.choices["reamp"].add_argument("--wet-ch", type=int, required=True)
    sub.choices["reamp"].add_argument("--name", required=True)
    sub.choices["reamp"].add_argument("--out-gain-db", type=float, default=0.0)
    s = sub.add_parser("probe")
    s.add_argument("--devices", type=int, nargs="+", required=True)
    s.add_argument("--seconds", type=float, default=10)
    s.add_argument("--sr", type=int, default=48000)
    s = sub.add_parser("live2")
    for k in ("--dry-device", "--dry-ch", "--wet-device", "--wet-ch"):
        s.add_argument(k, type=int, required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--seconds", type=float, default=None)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--sr", type=int, default=48000)
    a = p.parse_args()
    if isinstance(getattr(a, "device", None), str) and a.device.isdigit():
        a.device = int(a.device)
    {"monitor": cmd_monitor, "live": cmd_live, "reamp": cmd_reamp, "probe": cmd_probe,
     "live2": cmd_live2}[a.cmd](a)


if __name__ == "__main__":
    main()
