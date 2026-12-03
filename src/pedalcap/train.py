"""Training loop.

    python -m pedalcap.train --data data/processed --out runs/carbonx

(From the repo root with `PYTHONPATH=src`, or via the Colab notebook.)

    python -m pedalcap.train --arch wavenet --out runs/wavenet     # the CNN comparison model

LSTM recipe (Wright et al. 2020, also used by GuitarML):
  * cut the training audio into 0.5 s segments, shuffle, batch them
  * for each batch: feed the first `warmup` samples without learning (so the LSTM's
    memory is "warmed up" like it would be mid-song), then step through the rest in
    chunks of `tbptt` samples, updating the weights after every chunk
    ("truncated back-propagation through time")
  * check the validation set every epoch, keep the best model, stop when it stops improving

The WaveNet (CNN) has no recurrent state to carry, so each batch is simply one forward
pass over the whole 0.5 s segment; the first receptive-field's worth of output (which only
saw zero padding) is left out of the loss.

Everything needed to resume is saved to --out, so a Colab disconnect only costs a few minutes:
just run the same command again.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import epoch_batches, load_split, to_segments
from .losses import esr, pre_emphasis, training_loss
from .model import PedalLSTM, build_model, load_checkpoint, save_checkpoint


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"  # (MPS is slower than CPU for tiny LSTMs)


@torch.no_grad()
def evaluate_segments(model, x, y, device, seg_len=4 * 48000, warmup=1000, batch_size=16):
    """Fast validation: 4 s chunks in parallel, ignoring each chunk's warm-up."""
    model.eval()
    xs, ys = to_segments(x, y, seg_len)
    if len(xs) == 0:  # very short val set
        xs, ys = torch.from_numpy(x)[None, :, None], torch.from_numpy(y)[None, :, None]
    preds = []
    for i in range(0, len(xs), batch_size):
        p, _ = model(xs[i:i + batch_size].to(device))
        preds.append(p.cpu())
    p = torch.cat(preds)[:, warmup:]
    t = ys[:, warmup:]
    return {
        "loss": float(training_loss(p, t)),
        "esr": float(esr(p, t)),
        "esr_pre": float(esr(pre_emphasis(p), pre_emphasis(t))),
    }


def train(args) -> Path:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    xtr, ytr = load_split(args.data, "train", args.sr)
    xva, yva = load_split(args.data, "val", args.sr)
    if args.max_train_seconds:
        n = int(args.max_train_seconds * args.sr)
        xtr, ytr = xtr[:n], ytr[:n]
    print(f"device={device}  train={len(xtr) / args.sr:.1f}s  val={len(xva) / args.sr:.1f}s")

    if args.arch == "lstm":
        model = PedalLSTM(args.hidden, args.layers)
    else:
        model = build_model("wavenet", channels=args.channels, kernel_size=args.kernel_size,
                            layers_per_stack=args.layers_per_stack, stacks=args.stacks)
    model = model.to(device)
    warmup = max(args.warmup, getattr(model, "receptive_field", 0))
    lr = args.lr or (5e-3 if args.arch == "lstm" else 2e-3)
    # The CNN takes one weight update per batch (the LSTM takes ~11), so give it shorter
    # segments and smaller batches -> many more updates per epoch.
    seg_len = args.seg_len or (24000 if args.arch == "lstm" else warmup + 8192)
    batch_size = args.batch_size or (40 if args.arch == "lstm" else 16)
    print(f"model={args.arch} {model.config}  params={model.n_params()}  loss warm-up={warmup} samples")
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=args.lr_patience)
    history, start_epoch, best, bad_epochs = [], 0, float("inf"), 0

    last_ck = out / "last.pt"
    if last_ck.exists() and not args.fresh:
        _, ck = load_checkpoint(last_ck)
        if ck["config"] == model.config and ck.get("arch", "lstm") == model.arch:
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            history, start_epoch = ck["history"], ck["epoch"] + 1
            best, bad_epochs = ck["best"], ck["bad_epochs"]
            print(f"Resumed from epoch {start_epoch} (best val loss {best:.4f})")
        else:
            print("last.pt has a different model size; starting fresh")
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, losses = time.time(), []
        for xb, yb in epoch_batches(xtr, ytr, seg_len, batch_size, rng):
            xb, yb = xb.to(device), yb.to(device)
            if model.arch != "lstm":  # CNN: one step per batch
                pred, _ = model(xb)
                loss = training_loss(pred[:, warmup:], yb[:, warmup:])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
                continue
            with torch.no_grad():
                _, state = model(xb[:, :args.warmup])
            for s in range(args.warmup, xb.shape[1], args.tbptt):
                pred, state = model(xb[:, s:s + args.tbptt], state)
                loss = training_loss(pred, yb[:, s:s + args.tbptt])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                state = tuple(z.detach() for z in state)
                losses.append(loss.item())
        val = evaluate_segments(model, xva, yva, device, warmup=warmup)
        sched.step(val["loss"])
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)), **{f"val_{k}": v for k, v in val.items()},
               "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        improved = val["loss"] < best
        if improved:
            best, bad_epochs = val["loss"], 0
            save_checkpoint(out / "best.pt", model, args.sr, epoch=epoch, val=val)
        else:
            bad_epochs += 1
        print(f"epoch {epoch:3d}  train {rec['train_loss']:.4f}  val {val['loss']:.4f}  "
              f"ESR {val['esr']:.4f}  lr {rec['lr']:.1e}  {rec['seconds']}s {'*' if improved else ''}")
        save_checkpoint(last_ck, model, args.sr, optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        history=history, epoch=epoch, best=best, bad_epochs=bad_epochs)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if bad_epochs >= args.patience:
            print(f"No improvement for {args.patience} epochs - stopping.")
            break

    best_model, _ = load_checkpoint(out / "best.pt")
    if best_model.arch != "lstm":
        print(f"Best val loss {best:.4f}.  (.nam export is only for the LSTM; "
              f"play this one with scripts/live.py)")
        return out
    best_model.export_nam(str(out / f"{args.name}.nam"), args.sr, metadata={
        "name": args.name, "gear_type": "pedal", "gear_make": args.gear_make,
        "gear_model": args.gear_model, "tone_type": "overdrive"})
    print(f"Best val loss {best:.4f}.  Exported {out / (args.name + '.nam')}")
    return out


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="runs/carbonx")
    p.add_argument("--name", default="carbonx", help="name of the exported .nam model")
    p.add_argument("--gear-make", default="Browne Amplification")
    p.add_argument("--gear-model", default="Carbon X")
    p.add_argument("--sr", type=int, default=48000)
    p.add_argument("--arch", choices=["lstm", "wavenet"], default="lstm")
    p.add_argument("--hidden", type=int, default=24, help="LSTM size (bigger = more accurate, more CPU)")
    p.add_argument("--layers", type=int, default=1, help="LSTM layers")
    p.add_argument("--channels", type=int, default=16, help="WaveNet channels")
    p.add_argument("--kernel-size", type=int, default=3, help="WaveNet kernel size")
    p.add_argument("--layers-per-stack", type=int, default=10, help="WaveNet: dilations 1,2,4..2^(n-1)")
    p.add_argument("--stacks", type=int, default=2, help="WaveNet: how many times to repeat the dilations")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=25, help="stop after this many epochs without improvement")
    p.add_argument("--lr", type=float, default=None, help="default: 5e-3 LSTM, 2e-3 WaveNet")
    p.add_argument("--lr-patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=None, help="default: 40 LSTM, 16 WaveNet")
    p.add_argument("--seg-len", type=int, default=None,
                   help="segment length in samples; default 24000 (0.5 s) LSTM, receptive field + 8192 WaveNet")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--tbptt", type=int, default=2048)
    p.add_argument("--max-train-seconds", type=float, default=None,
                   help="use only the first N seconds of training audio (for the data-size experiment)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fresh", action="store_true", help="ignore last.pt and start over")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
