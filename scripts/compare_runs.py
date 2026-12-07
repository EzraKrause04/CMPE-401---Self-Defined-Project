"""Compare trained models side by side, all evaluated on THIS machine (fair speed numbers).

    python scripts/compare_runs.py --runs runs/carbonx_h24 runs/wavenet_c16

Writes results/comparison.md (table for the report), results/comparison.json and
results/comparison.png (bar charts: test ESR, size, real-time speed).
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pedalcap import evaluate  # noqa: E402

LABELS = {"lstm": "LSTM (RNN)", "wavenet": "WaveNet (dilated CNN)"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--data", default=str(_path.ROOT / "data" / "processed"))
    p.add_argument("--out", default=str(_path.ROOT / "results"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in a.runs:
        print(f"\n=== {run} ===")
        m = evaluate.main(["--run", run, "--data", a.data])
        m["run"] = Path(run).name
        m["label"] = LABELS.get(m["arch"], m["arch"])
        rows.append(m)
    (out / "comparison.json").write_text(json.dumps(rows, indent=2))

    lines = [
        "| Model | Weights | Test ESR | Test ESR (pre-emph.) | Real-time speed (1 CPU thread) | Epochs | Train time* |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in rows:
        lines.append(f"| {m['label']} | {m['params']:,} | {m['esr']:.4f} | {m['esr_pre_emphasis']:.4f} | "
                     f"{m['realtime_factor_cpu_1thread']}x | {m.get('epochs', '-')} | "
                     f"{m.get('train_minutes', '-')} min |")
    lines += ["", f"Baseline (output = dry input): ESR {rows[0]['esr_if_model_output_dry']:.3f}. "
              f"Test set: {rows[0]['seconds']} s of held-out playing.",
              "*Training time depends on the machine each model was trained on (see report)."]
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    names = [m["label"].split(" (")[0] for m in rows]
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"][: len(rows)]
    for ax, key, title, log in (
        (axs[0], "esr", "Test ESR (lower = better)", False),
        (axs[1], "params", "Weights (smaller = cheaper)", False),
        (axs[2], "realtime_factor_cpu_1thread", "Real-time speed, 1 CPU thread\n(>1 = can play live)", False),
    ):
        vals = [m[key] for m in rows]
        ax.bar(names, vals, color=colors)
        if log:
            ax.set_yscale("log")
        if key == "realtime_factor_cpu_1thread":
            ax.axhline(1, color="0.4", ls="--", lw=1)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.4f}" if key == "esr" else f"{v:,}", (i, v), ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=150)
    print(f"\nWrote {out}/comparison.md, comparison.json, comparison.png")


if __name__ == "__main__":
    main()
