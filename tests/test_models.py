import torch

from src.models.cnn import SpectrogramResNet, spec_augment


def test_cnn_outputs_one_logit_per_clip():
    model = SpectrogramResNet()
    x = torch.randn(4, 1, 128, 469)
    assert model(x).shape == (4,)


def test_spec_augment_keeps_shape_and_leaves_input_untouched():
    x = torch.ones(2, 1, 128, 469)
    y = spec_augment(x, freq_mask=15, time_mask=40, n_masks=2)
    assert y.shape == x.shape
    assert torch.equal(x, torch.ones_like(x))