"""Compute features once and cache them in data/features/ so training is fast.

Per split we save:
    {split}_mel.npy     log-mel spectrograms, shape (N, n_mels, frames), float16
    {split}_mfcc.npy    mean and std of each MFCC over time, shape (N, 2 * n_mfcc)
    {split}_labels.npy  0 = human, 1 = AI

Usage:
    python -m src.features.extract --config configs/data.yaml
"""
import argparse

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src.utils import PROJECT_ROOT, load_config


def log_mel(y, sr, n_fft, hop_length, n_mels):
    """Log-scaled mel spectrogram in dB (input for the CNN)."""
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    return librosa.power_to_db(mel, ref=np.max)


def mfcc_stats(y, sr, n_mfcc):
    """Mean and standard deviation of each MFCC over time (input for the baseline)."""
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    feat = cfg["features"]
    out_dir = cfg["paths"]["features_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(cfg["paths"]["manifest"])
    for split, df in manifest.groupby("split"):
        mels, mfccs = [], []
        for path in tqdm(df["path"], desc=split):
            y, sr = sf.read(PROJECT_ROOT / path, dtype="float32")
            mels.append(log_mel(y, sr, feat["n_fft"], feat["hop_length"], feat["n_mels"]).astype(np.float16))
            mfccs.append(mfcc_stats(y, sr, feat["n_mfcc"]))
        np.save(out_dir / f"{split}_mel.npy", np.stack(mels))
        np.save(out_dir / f"{split}_mfcc.npy", np.stack(mfccs).astype(np.float32))
        np.save(out_dir / f"{split}_labels.npy", df["label"].to_numpy())
        print(f"{split}: {len(df)} clips, mel shape {mels[0].shape}")


if __name__ == "__main__":
    main()
