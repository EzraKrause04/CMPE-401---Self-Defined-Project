"""Play through your trained model live, in pure Python (no plugin needed).

    python scripts/live.py --model runs/carbonx/best.pt --in-device "TONEX One" --in-ch 1 \
        --out-device "External Headphones"

Press Enter to toggle between the model and your dry guitar (handy for the demo video).
Press q then Enter to quit.

The NAM plugin (see README) is the lower-latency way to play; this script is here so
the whole chain is your own code, and as a fallback.
"""
import argparse
import sys

import _path  # noqa: F401
import numpy as np
import sounddevice as sd
import torch

from pedalcap.model import load_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="a .pt checkpoint (e.g. runs/carbonx/best.pt)")
    p.add_argument("--in-device", required=True)
    p.add_argument("--in-ch", type=int, default=1)
    p.add_argument("--out-device", default=None, help="default: same as input device")
    p.add_argument("--block", type=int, default=128, help="samples per block; lower = less latency")
    p.add_argument("--out-gain-db", type=float, default=-6.0)
    a = p.parse_args()
    dev_in = int(a.in_device) if a.in_device.isdigit() else a.in_device
    dev_out = a.out_device or a.in_device
    dev_out = int(dev_out) if str(dev_out).isdigit() else dev_out

    torch.set_num_threads(1)
    model, ck = load_checkpoint(a.model)
    model.eval()
    sr = ck["sample_rate"]
    h0, c0 = model._settled_state()
    st = {"state": (h0[:, None].contiguous(), c0[:, None].contiguous()), "on": True, "late": 0}
    gain = 10 ** (a.out_gain_db / 20)
    n_in = int(sd.query_devices(dev_in, "input")["max_input_channels"])
    n_out = min(2, int(sd.query_devices(dev_out, "output")["max_output_channels"]))

    def cb(indata, outdata, frames, t, status):
        if status:
            st["late"] += 1
        x = indata[:, a.in_ch - 1]
        with torch.no_grad():
            y, st["state"] = model(torch.from_numpy(x.copy())[None, :, None], st["state"])
        y = y[0, :, 0].numpy() if st["on"] else x
        outdata[:] = np.clip(gain * y, -1, 1)[:, None]

    with sd.Stream(device=(dev_in, dev_out), samplerate=sr, blocksize=a.block,
                   channels=(n_in, n_out), dtype="float32", latency="low", callback=cb) as s:
        print(f"Live at {sr} Hz, block {a.block} ({1000 * a.block / sr:.1f} ms). "
              f"Reported latency in/out: {1000 * s.latency[0]:.1f}/{1000 * s.latency[1]:.1f} ms")
        print("Enter = toggle model/dry,  q+Enter = quit")
        while True:
            cmd = sys.stdin.readline().strip().lower()
            if cmd == "q":
                break
            st["on"] = not st["on"]
            print("MODEL" if st["on"] else "DRY", f"(audio dropouts so far: {st['late']})")


if __name__ == "__main__":
    main()
