"""Model 1: a small ResNet-style CNN trained from scratch on log-mel spectrograms."""
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection (He et al., 2016).
    When the shape changes, a 1x1 convolution makes the skip match."""

    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.skip(x))


class SpectrogramResNet(nn.Module):
    """Input: (batch, 1, n_mels, frames). Output: one logit per clip (>0 means AI)."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, channels[0], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels[0]), nn.ReLU())
        blocks, in_ch = [], channels[0]
        for out_ch in channels:
            blocks.append(ResidualBlock(in_ch, out_ch, stride=2))  # halve height and width
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)  # works for any spectrogram size
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, 1)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x)).squeeze(1)


def spec_augment(x, freq_mask, time_mask, n_masks):
    """SpecAugment (Park et al., 2019): zero out random frequency bands and time spans.
    x: (batch, 1, n_mels, frames), already normalized so 0 is the mean value."""
    x = x.clone()
    b, _, n_mels, frames = x.shape
    for i in range(b):
        for _ in range(n_masks):
            f = torch.randint(0, freq_mask + 1, (1,)).item()
            f0 = torch.randint(0, n_mels - f + 1, (1,)).item()
            x[i, :, f0:f0 + f, :] = 0
            t = torch.randint(0, time_mask + 1, (1,)).item()
            t0 = torch.randint(0, frames - t + 1, (1,)).item()
            x[i, :, :, t0:t0 + t] = 0
    return x
