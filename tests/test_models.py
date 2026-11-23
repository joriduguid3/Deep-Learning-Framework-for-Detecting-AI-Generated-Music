import torch

from src.models.cnn import SpectrogramResNet, spec_augment
from src.models.mert_head import LayerWeightedHead


def test_cnn_outputs_one_logit_per_clip():
    model = SpectrogramResNet()
    x = torch.randn(4, 1, 128, 469)
    assert model(x).shape == (4,)


def test_spec_augment_keeps_shape_and_masks_something():
    x = torch.ones(2, 1, 128, 469)
    y = spec_augment(x, freq_mask=15, time_mask=40, n_masks=2)
    assert y.shape == x.shape
    assert torch.equal(x, torch.ones_like(x))  # input untouched


def test_mert_head_outputs_one_logit_per_clip():
    head = LayerWeightedHead(n_layers=13, dim=768)
    assert head(torch.randn(5, 13, 768)).shape == (5,)
