from unittest.mock import patch

import pytest
import torch
from coqpit import Coqpit

from TTS.encoder.models.base_encoder import BaseEncoder


def test_partial_encoder_checkpoint():
    model = BaseEncoder()
    model.proj = torch.nn.Linear(2, 2)
    bias = model.proj.bias.detach().clone()
    weights = torch.ones_like(model.proj.weight)
    state = {"model": {"proj.weight": weights}, "step": 7}

    with patch("TTS.encoder.models.base_encoder.load_fsspec", return_value=state):
        criterion, step = model.load_checkpoint(Coqpit(), "encoder.pth")
        assert criterion is None
        assert step == 7
        assert torch.equal(model.proj.weight, weights)
        assert torch.equal(model.proj.bias, bias)

        with pytest.raises(RuntimeError):
            model.load_checkpoint(Coqpit(), "encoder.pth", eval=True)
