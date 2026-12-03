"""The neural networks. Both map dry guitar -> pedal output, one sample at a time.

PedalLSTM     a recurrent network (Lecture 10: RNN/LSTM). The main model.
PedalWaveNet  a dilated causal convolutional network (Lecture 9: CNNs, dilation,
              receptive field), WaveNet-style. Used as the comparison model.

Both use the same calling convention, `y, state = model(x, state)`, so the training,
evaluation and live-play code works with either one.

--- PedalLSTM ---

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


class _PedalModel(nn.Module):
    arch = "base"

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def initial_state(self):
        """State to start streaming from (None = silence)."""
        return None

    @torch.no_grad()
    def process(self, x: np.ndarray, chunk: int = 48000, device: str = "cpu") -> np.ndarray:
        """Run a whole (long) mono numpy signal through the model, chunk by chunk,
        carrying the state across chunks so the result is exactly like streaming."""
        self.eval().to(device)
        out, state = [], self.initial_state()
        for s in range(0, len(x), chunk):
            xb = torch.as_tensor(x[s:s + chunk], dtype=torch.float32, device=device)[None, :, None]
            yb, state = self(xb, state)
            out.append(yb[0, :, 0].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)


class PedalLSTM(_PedalModel):
    arch = "lstm"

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

    def initial_state(self):
        h0, c0 = self._settled_state()
        return h0[:, None].contiguous(), c0[:, None].contiguous()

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


class PedalWaveNet(_PedalModel):
    """WaveNet-style stack of dilated *causal* 1-D convolutions (Damskägg et al. 2019,
    "Deep learning for tube amplifier emulation"; van den Oord et al. 2016).

    Each layer:  dilated conv (kernel k, dilation d)  ->  gated activation tanh(a)*sigmoid(b)
                 -> 1x1 conv  -> residual (back into the stack) + skip (to the output)
    Dilations double every layer (1, 2, 4, ... 512) so the receptive field grows
    exponentially with depth: 2 stacks of 10 layers with k=3 "see" 4093 samples (85 ms).
    "Causal" = output n only uses inputs <= n, which a real-time effect must obey.

    Streaming: each layer caches the last few samples it saw, so a long signal can be
    processed block by block (live) with exactly the same result as all at once.
    """
    arch = "wavenet"

    def __init__(self, channels: int = 16, kernel_size: int = 3, layers_per_stack: int = 10,
                 stacks: int = 2):
        super().__init__()
        self.channels, self.kernel_size = channels, kernel_size
        self.layers_per_stack, self.stacks = layers_per_stack, stacks
        self.dilations = [2 ** i for i in range(layers_per_stack)] * stacks
        self.input = nn.Conv1d(1, channels, 1)
        self.convs = nn.ModuleList(nn.Conv1d(channels, 2 * channels, kernel_size, dilation=d)
                                   for d in self.dilations)
        self.res_skip = nn.ModuleList(nn.Conv1d(channels, 2 * channels, 1) for _ in self.dilations)
        self.mix = nn.Conv1d(channels, 1, 1)

    @property
    def receptive_field(self) -> int:
        return (self.kernel_size - 1) * sum(self.dilations) + 1

    @property
    def config(self) -> dict:
        return {"channels": self.channels, "kernel_size": self.kernel_size,
                "layers_per_stack": self.layers_per_stack, "stacks": self.stacks}

    def forward(self, x: torch.Tensor, state=None):
        """x: (batch, time, 1) -> y: (batch, time, 1), new_state

        Each dilated layer keeps the last (k-1)*d samples of its own input as state, so a
        block of T new samples costs ~T work per layer no matter how large the receptive
        field is ("fast WaveNet" caching). state=None means silence before the start
        (zero padding at every layer), which is exactly how training sees the data too.
        """
        h = self.input(x.transpose(1, 2))  # (B, C, T)
        if state is None:
            state = [h.new_zeros(h.shape[0], self.channels, (self.kernel_size - 1) * d)
                     for d in self.dilations]
        new_state, skip = [], 0
        for conv, rs, buf in zip(self.convs, self.res_skip, state):
            hin = torch.cat([buf, h], dim=2)
            new_state.append(hin[:, :, hin.shape[2] - buf.shape[2]:])
            a, b = conv(hin).chunk(2, dim=1)  # "valid" conv: length T again, never looks ahead
            z = torch.tanh(a) * torch.sigmoid(b)
            r, s = rs(z).chunk(2, dim=1)
            h = h + r
            skip = skip + s
        y = self.mix(skip / len(self.dilations) ** 0.5)  # scaled so the start isn't too loud
        return y.transpose(1, 2), new_state


MODELS = {"lstm": PedalLSTM, "wavenet": PedalWaveNet}


def build_model(arch: str, **config) -> _PedalModel:
    return MODELS[arch](**config)


def save_checkpoint(path, model: _PedalModel, sample_rate: int, **extra):
    torch.save({"arch": model.arch, "config": model.config, "state_dict": model.state_dict(),
                "sample_rate": sample_rate, **extra}, path)


def load_checkpoint(path, map_location="cpu") -> tuple[_PedalModel, dict]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = build_model(ck.get("arch", "lstm"), **ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m, ck
