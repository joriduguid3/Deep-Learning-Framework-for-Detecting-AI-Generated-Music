"""Turn raw downloads into a balanced set of 10 s clips plus a manifest CSV.

For every clip we: load as mono, resample, cut or pad to exactly 10 s,
loudness-normalize, and save as FLAC (lossless). Then we split by group
so no source track or prompt crosses train/val/test.

Label convention used across the whole project: 1 = AI-generated, 0 = human.

Usage:
    python -m src.data.prepare --config configs/data.yaml
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import pyloudnorm as pyln
import soundfile as sf
from tqdm import tqdm

from src.data.split import check_no_leakage, group_split
from src.utils import PROJECT_ROOT, load_config, set_seed

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}


def find_audio(root):
    """All audio files under `root`, sorted so results do not depend on the OS.

    Skips macOS zip junk: the `__MACOSX` folder and `._name.wav` metadata files,
    which have audio extensions but contain no audio."""
    return sorted(
        p for p in Path(root).rglob("*")
        if p.suffix.lower() in AUDIO_EXTS
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    )


def load_clip(path, sr, seconds, offset=0.0):
    """Load `seconds` of mono audio at `sr`, zero-padding if the file is short."""
    y, _ = librosa.load(path, sr=sr, mono=True, offset=offset, duration=seconds)
    target = int(sr * seconds)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    return y[:target]


def normalize_loudness(y, sr, target_lufs):
    """Scale `y` to `target_lufs`. Returns None for silent clips, which we drop."""
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(y)
    if not np.isfinite(loudness):
        return None
    y = pyln.normalize.loudness(y, loudness, target_lufs)
    return np.clip(y, -1.0, 1.0)


def human_candidates(raw_dir):
    """FMA small: one row per track. The track id is the group."""
    rows = []
    for p in find_audio(Path(raw_dir) / "fma_small"):
        rows.append({"src": p, "label": 0, "source": "fma", "generator": "human", "group": f"fma_{p.stem}"})
    return pd.DataFrame(rows)


def ai_candidates(raw_dir):
    """FakeMusicCaps: one folder per generator. Clips made from the same MusicCaps
    prompt share a file name across generators, so the file name is the group."""
    rows = []
    for p in find_audio(Path(raw_dir) / "fakemusiccaps"):
        rows.append({"src": p, "label": 1, "source": "fakemusiccaps", "generator": p.parent.name,
                     "group": f"mc_{p.stem}"})
    return pd.DataFrame(rows)


def sample_balanced_by_generator(df, n, seed):
    """Shuffle candidates so that every generator is equally represented near the top."""
    df = df.sample(frac=1.0, random_state=seed)
    df["rank"] = df.groupby("generator").cumcount()
    return df.sort_values(["rank", "generator"]).drop(columns="rank").reset_index(drop=True)


def process(candidates, n_wanted, cfg, out_dir, offset):
    """Process candidates in order until `n_wanted` clips succeed. Broken or silent
    files are skipped, which is why we pass in more candidates than we need."""
    a = cfg["audio"]
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = []
    bar = tqdm(total=n_wanted, desc=out_dir.name)
    for row in candidates.itertuples(index=False):
        if len(kept) == n_wanted:
            break
        try:
            y = load_clip(row.src, a["sample_rate"], a["clip_seconds"], offset=offset)
        except Exception as e:  # FMA small contains a few corrupt MP3s
            print(f"skip {row.src.name}: {e}")
            continue
        y = normalize_loudness(y, a["sample_rate"], a["target_lufs"])
        if y is None:
            continue
        name = f"{row.generator}_{Path(row.src).stem}.flac"
        dest = out_dir / name
        sf.write(dest, y, a["sample_rate"])
        rec = row._asdict()
        rec["path"] = str(dest.relative_to(PROJECT_ROOT))
        kept.append(rec)
        bar.update(1)
    bar.close()
    if len(kept) < n_wanted:
        print(f"WARNING: only {len(kept)} of {n_wanted} clips available in {out_dir.name}")
    return pd.DataFrame(kept)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    raw, clips = cfg["paths"]["raw_dir"], cfg["paths"]["clips_dir"]
    n = cfg["dataset"]["clips_per_class"]

    human = human_candidates(raw).sample(frac=1.0, random_state=cfg["seed"])
    ai = sample_balanced_by_generator(ai_candidates(raw), n, cfg["seed"])
    print(f"Found {len(human)} human and {len(ai)} AI candidate files")

    # FMA tracks are 30 s; take the middle 10 s to skip intros and fade-outs.
    human_clips = process(human, n, cfg, clips / "human", offset=10.0)
    ai_clips = process(ai, n, cfg, clips / "ai", offset=0.0)

    df = pd.concat([human_clips, ai_clips], ignore_index=True).drop(columns="src")
    df = group_split(df, cfg["split"], cfg["seed"])
    check_no_leakage(df)

    manifest = cfg["paths"]["manifest"]
    df[["path", "label", "source", "generator", "group", "split"]].to_csv(manifest, index=False)
    print(f"Wrote {len(df)} clips to {manifest}")
    print(df.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
