import numpy as np

from src.features.extract import log_mel, mfcc_stats


def test_feature_shapes():
    sr = 24000
    y = np.sin(2 * np.pi * 440 * np.arange(sr * 10) / sr).astype(np.float32)
    mel = log_mel(y, sr, n_fft=1024, hop_length=512, n_mels=128)
    assert mel.shape == (128, 469)
    assert mfcc_stats(y, sr, n_mfcc=20).shape == (40,)
