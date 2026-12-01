"""The neural network: a small LSTM that maps dry guitar -> pedal output, one sample at a time.

Why an LSTM? It is the architecture from Wright et al. 2019/2020 ("Real-time guitar
amplifier emulation with deep learning"), it is tiny (a few thousand weights), it runs
in real time on a laptop CPU, and the free Neural Amp Modeler (NAM) plugin can load it.
That last part is what lets you play through your model live in a DAW or the NAM app.

Layout (kept identical to NAM's LSTM so the export is exact):
    x[n] (1 number) -> LSTM(hidden_size) -> Linear(hidden_size -> 1) -> y[n]
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import torch
from torch import nn

NAM_MODEL_VERSION = "0.5.4"


class PedalLSTM(nn.Module):
    def __init__(self, hidden_size: int = 24, num_layers: int = 1):
        super().__init__()
        self.hidden_size, self.num_layers = hidden_size, num_layers
        self.lstm = nn.LSTM(1, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, state=None):
        """x: (batch, time, 1) -> y: (batch, time, 1), new_state"""
        h, state = self.lstm(x, state)
        return self.head(h), state

    @property
    def config(self) -> dict:
        return {"hidden_size": self.hidden_size, "num_layers": self.num_layers}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def process(self, x: np.ndarray, chunk: int = 48000, device: str = "cpu") -> np.ndarray:
        """Run a whole (long) mono numpy signal through the model, chunk by chunk,
        carrying the LSTM state across chunks so the result is exactly like streaming."""
        self.eval().to(device)
        out, state = [], None
        for s in range(0, len(x), chunk):
            xb = torch.as_tensor(x[s:s + chunk], dtype=torch.float32, device=device)[None, :, None]
            yb, state = self(xb, state)
            out.append(yb[0, :, 0].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    # ------------------------------------------------------------------ NAM export
    @torch.no_grad()
    def _settled_state(self, n: int = 48000):
        """State after feeding silence for 1 s; NAM starts the plugin from this."""
        dev = next(self.parameters()).device
        _, (h, c) = self.lstm(torch.zeros(1, n, 1, device=dev))
        return h[:, 0], c[:, 0]  # (layers, hidden)

    @torch.no_grad()
    def nam_weights(self) -> np.ndarray:
        h0, c0 = self._settled_state()
        parts = []
        for i in range(self.num_layers):
            w = torch.cat([getattr(self.lstm, f"weight_ih_l{i}"),
                           getattr(self.lstm, f"weight_hh_l{i}")], dim=1)  # (4H, in+H), gates i,f,g,o
            b = getattr(self.lstm, f"bias_ih_l{i}") + getattr(self.lstm, f"bias_hh_l{i}")
            parts += [w, b, h0[i], c0[i]]
        parts += [self.head.weight, self.head.bias]
        return torch.cat([p.detach().flatten().cpu() for p in parts]).numpy()

    def to_nam_dict(self, sample_rate: int = 48000, metadata: dict | None = None) -> dict:
        t = datetime.now()
        meta = {"date": {"year": t.year, "month": t.month, "day": t.day,
                         "hour": t.hour, "minute": t.minute, "second": t.second}}
        meta.update(metadata or {})
        return {
            "version": NAM_MODEL_VERSION,
            "metadata": meta,
            "architecture": "LSTM",
            "config": {"input_size": 1, **self.config},
            "weights": self.nam_weights().astype(float).tolist(),
            "sample_rate": sample_rate,
        }

    def export_nam(self, path: str, sample_rate: int = 48000, metadata: dict | None = None):
        with open(path, "w") as f:
            json.dump(self.to_nam_dict(sample_rate, metadata), f)


def save_checkpoint(path, model: PedalLSTM, sample_rate: int, **extra):
    torch.save({"config": model.config, "state_dict": model.state_dict(),
                "sample_rate": sample_rate, **extra}, path)


def load_checkpoint(path, map_location="cpu") -> tuple[PedalLSTM, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = PedalLSTM(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m, ck
