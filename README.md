# Detecting AI-Generated Music

ENSF 519 Final Project, Group 13: Jori Duguid, Sebastian Nieto, Jacob Lever.

A binary classifier that predicts whether a 10-second music clip is AI-generated (1) or human-made (0).
We compare an MFCC + logistic regression baseline, a small ResNet-style CNN trained from scratch on
mel spectrograms, and a pretrained MERT-95M backbone with a linear head.

> Status: data pipeline done. Models and evaluation are in progress.

## Project layout

```
configs/data.yaml        all data and feature settings (paths, sample rate, split, seed)
src/utils.py             config loading, seeding, device selection
src/data/download.py     downloads FMA small and FakeMusicCaps into data/raw/
src/data/prepare.py      makes balanced 10 s clips and data/manifest.csv
src/data/split.py        group-aware 70/15/15 split (no track crosses splits)
src/features/extract.py  caches log-mel spectrograms and MFCC stats in data/features/
tests/                   unit tests (run with pytest)
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Apple Silicon, PyTorch uses the MPS backend automatically. Decoding FMA's MP3 files may need
ffmpeg (`brew install ffmpeg`) if your libsndfile is older than 1.1.

## Data

| Class | Source | Notes |
|---|---|---|
| Human (0) | [FMA small](https://github.com/mdeff/fma) | 8,000 30 s tracks, ~7.2 GB. We take the middle 10 s of each. |
| AI (1) | [FakeMusicCaps](https://zenodo.org/records/15063698) | 10 s clips from several text-to-music models, sampled evenly across generators. |

Every clip is converted to mono, resampled to 24 kHz, cut or padded to 10 s, loudness-normalized
to -23 LUFS and saved as FLAC. Clips are split 70/15/15 by *group* (FMA track id, or MusicCaps
prompt id for AI clips) so nothing from one source appears in more than one split.

## Reproducing

Run from the project root:

```bash
python -m src.data.download --config configs/data.yaml   # ~1 h depending on connection
python -m src.data.prepare  --config configs/data.yaml   # writes data/clips/ and data/manifest.csv
python -m src.features.extract --config configs/data.yaml # writes data/features/
pytest
```

Every random choice uses `seed` from the config, so re-running gives the same clips and split.

## Acknowledgements

- Datasets: FMA (Defferrard et al., 2017); FakeMusicCaps (Comanducci et al., 2025).
- Libraries: librosa, pyloudnorm, scikit-learn, PyTorch, Hugging Face Transformers.
- AI tool use: Claude (Anthropic) was used to help draft the initial project structure and data
  pipeline code. All code was reviewed, run and committed by the team.
