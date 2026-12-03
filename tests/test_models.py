"""Sanity checks for both models.

    PYTHONPATH=src pytest tests
"""
import numpy as np
import pytest
import torch

from pedalcap.model import PedalLSTM, PedalWaveNet, load_checkpoint, save_checkpoint

MODELS = [lambda: PedalLSTM(8), lambda: PedalWaveNet(channels=4, layers_per_stack=6, stacks=2)]


@pytest.mark.parametrize("make", MODELS)
def test_causal(make):
    """Changing a future input must not change past outputs (needed for real time)."""
    torch.manual_seed(0)
    m = make().eval()
    x = torch.randn(1, 2000, 1) * 0.3
    x2 = x.clone()
    x2[:, 1500:] += 0.5
    with torch.no_grad():
        y1, _ = m(x)
        y2, _ = m(x2)
    assert torch.allclose(y1[:, :1500], y2[:, :1500], atol=1e-6)
    assert not torch.allclose(y1[:, 1500:], y2[:, 1500:])


@pytest.mark.parametrize("make", MODELS)
def test_streaming_matches_one_shot(make):
    """Processing block-by-block (like live play) == processing all at once."""
    torch.manual_seed(0)
    m = make().eval()
    x = (np.random.default_rng(0).standard_normal(5000) * 0.3).astype(np.float32)
    whole = m.process(x, chunk=len(x))
    blocks = m.process(x, chunk=128)
    np.testing.assert_allclose(whole, blocks, atol=1e-5)


@pytest.mark.parametrize("make", MODELS)
def test_checkpoint_roundtrip(tmp_path, make):
    torch.manual_seed(0)
    m = make()
    save_checkpoint(tmp_path / "m.pt", m, 48000)
    m2, ck = load_checkpoint(tmp_path / "m.pt")
    assert type(m2) is type(m) and ck["sample_rate"] == 48000
    x = np.zeros(300, np.float32)
    x[10] = 1.0
    np.testing.assert_allclose(m.process(x), m2.process(x), atol=1e-7)


def test_wavenet_receptive_field():
    assert PedalWaveNet(kernel_size=3, layers_per_stack=10, stacks=2).receptive_field == 4093
