"""Check that our .nam export gives the same output as the official NAM implementation.

    pip install neural-amp-modeler pytest
    PYTHONPATH=src pytest tests
"""
import json

import numpy as np
import pytest
import torch

from pedalcap.model import PedalLSTM

nam_models = pytest.importorskip("nam.models")


@pytest.mark.parametrize("hidden,layers", [(8, 1), (24, 1), (12, 2)])
def test_export_matches_nam(tmp_path, hidden, layers):
    torch.manual_seed(0)
    ours = PedalLSTM(hidden, layers)
    path = tmp_path / "m.nam"
    ours.export_nam(str(path))
    cfg = json.loads(path.read_text())
    theirs = nam_models.init_from_nam(cfg)
    theirs.eval()

    x = 0.5 * np.sin(2 * np.pi * 110 * np.arange(9600) / 48000).astype(np.float32)
    # Both start from the "settled after silence" state, which is what the plugin uses.
    h0, c0 = ours._settled_state()
    with torch.no_grad():
        y_ours, _ = ours(torch.from_numpy(x)[None, :, None], (h0[:, None], c0[:, None]))
        y_theirs = theirs(torch.from_numpy(x)[None], pad_start=False)
    np.testing.assert_allclose(y_ours[0, :, 0].numpy(), y_theirs[0].numpy(), atol=1e-5)
