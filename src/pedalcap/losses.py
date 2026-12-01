"""Loss functions.

ESR (error-to-signal ratio) = energy of the error / energy of the target.
0 is perfect; ~0.01 (1%) is very hard to tell apart by ear for a drive pedal; > 0.1 is audibly off.
We apply a "pre-emphasis" high-pass filter before ESR during training so the model
cares about the high-frequency fizz/grit and not just the loud bass content
(Wright et al. 2020). A small DC term keeps the output from drifting off zero.
"""
import torch


def pre_emphasis(x: torch.Tensor, coef: float = 0.85) -> torch.Tensor:
    """y[n] = x[n] - coef * x[n-1]   along the time axis (dim 1)."""
    return torch.cat([x[:, :1], x[:, 1:] - coef * x[:, :-1]], dim=1)


def esr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sum((target - pred) ** 2) / (torch.sum(target ** 2) + eps)


def dc_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.mean(torch.mean(target - pred, dim=1) ** 2) / (torch.mean(target ** 2) + eps)


def training_loss(pred, target, pre_coef: float = 0.85):
    return esr(pre_emphasis(pred, pre_coef), pre_emphasis(target, pre_coef)) + dc_loss(pred, target)
