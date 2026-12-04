# Detecting AI-Generated Music

**ENSF 519 Final Project · Group 13** · Jori Duguid, Sebastian Nieto, Jacob Lever

Streaming platforms are being flooded with tracks from text-to-music generators such as Suno and
Udio. This project trains a binary classifier that takes a **10-second music clip** and outputs the
**probability that it is AI-generated** (1 = AI, 0 = human). We compare three models:

| | Model | Input | Trained from |
|---|---|---|---|
| Baseline | MFCC statistics + logistic regression | 40 MFCC mean/std features | scratch |
| Model 1 | Small ResNet-style CNN + SpecAugment | 128 × 469 log-mel spectrogram | scratch |
| Model 2 | Frozen MERT-95M + layer-weighted linear head | 24 kHz waveform | pretrained backbone (frozen), head from scratch |

> **Status:** complete. Data pipeline, all three models, and the held-out test-set evaluation are done.
> Trained checkpoints and all results are committed in `outputs/`.

---

## Quick start

```bash
git clone https://github.com/joriduguid3/Deep-Learning-Framework-for-Detecting-AI-Generated-Music.git
cd Deep-Learning-Framework-for-Detecting-AI-Generated-Music
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                # unit tests, no data needed
```

Then choose one of the two paths below.

### Path A: check the test results with the included checkpoints (no 21 GB download)

The test-split features (`data/features/test_*.npy`, about 55 MB) and the exact split
(`data/manifest.csv`) are committed, so the main results table can be reproduced straight away:

```bash
jupyter lab        # open notebooks/05_evaluate.ipynb → Kernel → Restart Kernel and Run All
```

This loads the three committed checkpoints from `outputs/`, predicts the 374 test clips and
rewrites `outputs/eval/` (results table, ROC curves, confusion matrices, accuracy per generator).

### Path B: rebuild everything from the raw audio

```bash
python -m src.data.download      # ~21 GB, roughly 1 h depending on connection
python -m src.data.prepare       # 5–15 min: builds 2,500 clips + data/manifest.csv
python -m src.features.extract   # caches spectrograms and MFCCs
jupyter lab                      # then run notebooks/01 → 05 in order
```

Every script reads its settings from `configs/`, so no paths are hard-coded and the commands work
from the project root on macOS, Linux and Windows.

---

## Requirements

- Python 3.10 or newer (tested on Python 3.14 on macOS with Apple M4 Pro, and Python 3.11.9 on Windows with NVIDIA RTX 4070)
- Path A: under 1 GB of disk space. Path B: about 50 GB for downloaded archives, extracted audio, clips and features
- GPU optional: PyTorch picks CUDA, then Apple MPS, then CPU automatically
- If MP3 decoding fails, install ffmpeg (`brew install ffmpeg` or `apt install ffmpeg`)

---

## Data

| Class | Source | What we use |
|---|---|---|
| Human (0) | [FMA small](https://github.com/mdeff/fma) | 8,000 tracks of 30 s; we take the middle 10 s of a random 1,250 |
| AI (1) | [FakeMusicCaps](https://zenodo.org/records/15063698) | 1,250 clips of 10 s, sampled evenly from 5 text-to-music models (MusicGen-medium, AudioLDM2, MusicLDM, Mustango, Stable Audio Open) |

**Preprocessing** (`src/data/prepare.py`): each clip is converted to mono, resampled to 24 kHz,
cut or zero-padded to exactly 10 s, loudness-normalized to −23 LUFS (so the model can't use volume
as a shortcut) and saved as lossless FLAC. Silent or corrupt files are skipped.

**Split** (`src/data/split.py`): 70 / 15 / 15 train / val / test, stratified by label and split
by **group**: the FMA track id, or the MusicCaps prompt id for AI clips. Clips generated from the
same prompt by different models always land in the same split, so there is no leakage. The check
runs in `prepare.py`, again in notebook 01, and in `tests/test_split.py`.

| Split | Human | AI | Total |
|---|---|---|---|
| Train | 875 | 878 | 1,753 |
| Val | 187 | 186 | 373 |
| Test | 188 | 186 | 374 |

The raw audio and clips are not stored in git because they are too large; the scripts above
recreate them, and every random choice uses `seed: 519` from `configs/data.yaml`. Only
`data/manifest.csv` and the test-split features are committed (see Path A).

---

## Reproducing the results

| Step | Run | Produces |
|---|---|---|
| 1. Data | `python -m src.data.download`, `prepare`, `extract` | `data/clips/`, `data/manifest.csv`, `data/features/` |
| 2. Explore | `notebooks/01_explore_data.ipynb` | `outputs/figures/` (class balance, spectrograms, average spectrum) |
| 3. Baseline | `notebooks/02_train_baseline.ipynb` (under 1 s) | `outputs/baseline/` |
| 4. Model 1 | `notebooks/03_train_cnn.ipynb` (about 2 min on M4 Pro) | `outputs/cnn/` |
| 5. Model 2 | `notebooks/04_train_mert.ipynb` (first run downloads MERT, ~380 MB, and embeds all clips in about 4 min on M4 Pro; the head then trains in seconds) | `outputs/mert/` |
| 6. Evaluate | `notebooks/05_evaluate.ipynb` | `outputs/eval/`: main results table, ROC curves, confusion matrices, accuracy per generator |

Run each notebook with **Kernel → Restart Kernel and Run All**. Each training notebook saves the
following in `outputs/<model>/`:

- `model.pt` / `model.joblib`: the trained checkpoint (included in this repo, all under 5 MB)
- `results.json`: parameter count, training time and validation metrics
- `history.json` and `curves.png`: per-epoch loss and validation ROC-AUC (CNN and MERT)

Hyperparameters for all models are in `configs/train.yaml`. Models are selected on validation
ROC-AUC with early stopping, and the test set is only used once, in notebook 05.

**Notes on exact reproduction**

- Notebook 05 checks that `data/manifest.csv` lines up with the cached test features and stops
  with an error if it does not.
- The committed checkpoints reproduce the table below exactly. Retraining uses the same seed, but
  GPU training (MPS or CUDA) is not bit-for-bit deterministic, so retrained models can differ from
  the table by a clip or two.

---

## Results

Held-out test set of 374 clips (188 human and 186 AI), evaluated using a fixed classification threshold of 0.5. ROC-AUC includes a 95% bootstrap confidence interval (1,000 resamples).

| Model | Params | Train time | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| MFCC + LogReg | 41 | 0.03 s | 0.9626 | 0.9574 | 0.9677 | 0.9626 | 0.9964 (0.9929–0.9989) |
| ResNet CNN | 307,665 | 101.45 s | 0.9652 | 1.0000 | 0.9301 | 0.9638 | 0.9991 (0.9980–0.9999) |
| MERT + head | 2,318 (+94.4M frozen) | 3.44 s | 0.9813 | 0.9735 | 0.9892 | 0.9813 | 0.9995 (0.9986–1.0000) |

MERT's training time covers the classification head only and excludes the one-time embedding step (about 3.6 min for all 2,500 clips on an M4 Pro).

MERT achieved the highest test accuracy (98.13%), missing only 2 of 186 AI clips and flagging 5 of 188 human clips. The CNN produced no false positives but missed 13 AI clips. Both deep models had a higher ROC-AUC than the MFCC baseline, but the confidence intervals overlap, so the differences should be interpreted cautiously. MusicGen-medium was the hardest generator for all three models: the CNN caught 81.4% of its clips, the baseline 90.7% and MERT 97.7%. AudioLDM2 and MusicLDM clips were all detected by every model.

The baseline is already very strong because AI clips in this dataset have almost no energy above about 8 kHz (see `outputs/figures/avg_spectrum.png`). The report discusses this as a dataset shortcut.

**Evaluation figures:**
- [ROC curves](outputs/eval/roc_curves.png)
- [Confusion matrices](outputs/eval/confusion_matrices.png)
- [Accuracy by generator](outputs/eval/accuracy_by_generator.png)
- [Full test results](outputs/eval/test_results.csv)

---

## Project layout

```
configs/
  data.yaml               data and feature settings (paths, sample rate, split, seed)
  train.yaml              hyperparameters for all models
src/
  utils.py                config loading, seeding, device selection
  metrics.py              accuracy, precision, recall, F1, ROC-AUC, bootstrap AUC interval and per-group accuracy
  plots.py                plotting helpers used by the notebooks
  training.py             PyTorch training loop with early stopping on val ROC-AUC
  data/download.py        downloads FMA small and FakeMusicCaps into data/raw/
  data/prepare.py         builds balanced 10 s clips and data/manifest.csv
  data/split.py           group-aware 70/15/15 split + leakage check
  features/extract.py     caches log-mel spectrograms and MFCC stats
  models/cnn.py           Model 1: ResNet CNN and SpecAugment
  models/mert_head.py     Model 2: MERT embedding extraction and layer-weighted head
notebooks/                01 explore · 02 baseline · 03 CNN · 04 MERT · 05 evaluate
tests/                    unit tests for the split, features, models and metrics
outputs/                  checkpoints, metrics and figures (tracked in git)
  eval/                   held-out test results and evaluation figures from notebook 05
data/                     raw audio, clips and features (not in git, made by the scripts),
                          except manifest.csv and features/test_*.npy, which are committed
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root, or start Jupyter there. |
| pytest says "import file mismatch" | A copy of the project is inside the repo folder. Move it out and delete `__pycache__` folders. |
| MERT fails to load in notebook 04 | MERT uses custom model code; try `pip install "transformers<4.50"`. |
| MERT returns no hidden states in notebook 04 | Newer transformers ignore `output_hidden_states` in MERT's custom code. `embed_clips` collects the 13 layers with forward hooks instead, so no downgrade is needed for this. |
| A few "skip …" lines during `prepare` | Expected: FMA small contains some corrupt MP3s, which are skipped. |
| Download stops partway | Re-run the same command. Finished files are skipped, and partial ones restart. |

---

## Team contributions

| Member | Work |
|---|---|
| Jori Duguid | Project setup and configs; data pipeline (download, clip preparation, group-aware split and leakage tests, feature caching); metrics and plotting helpers; notebooks 01 (data exploration) and 02 (MFCC baseline); ResNet CNN architecture, SpecAugment and the shared training loop |
| Jacob Lever | CNN training (notebook 03); all MERT work: embedding extraction and caching, the layer-weighted head, the forward-hook fix for hidden states, MERT tests and notebook 04; README updates |
| Sebastian Nieto | Test-set evaluation (notebook 05); evaluation metrics (bootstrap AUC interval, per-generator accuracy) and their tests; results analysis and evaluation figures; README results section |

---

## Acknowledgements and references

**Datasets**
- M. Defferrard et al., "FMA: A Dataset for Music Analysis," ISMIR 2017. https://github.com/mdeff/fma
- L. Comanducci et al., "FakeMusicCaps: A Dataset for Detection and Attribution of Synthetic Music
  Generated via Text-to-Music Models," *J. Imaging*, 2025. https://doi.org/10.3390/jimaging11070242
  (data: https://zenodo.org/records/15063698)

**Pretrained model**
- Y. Li et al., "MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised
  Training," ICLR 2024. Weights: https://huggingface.co/m-a-p/MERT-v1-95M

**Methods**
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016 (residual blocks).
- D. S. Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech
  Recognition," Interspeech 2019 (frequency and time masking).
- S. Yang et al., "SUPERB: Speech Processing Universal PERformance Benchmark," Interspeech 2021
  (frozen encoder with a learned weighted sum of hidden layers, used for the MERT head).

**Libraries:** PyTorch, Hugging Face Transformers, librosa, pyloudnorm, scikit-learn, NumPy,
pandas, matplotlib, Jupyter.

**AI tool use:** Claude (Anthropic) was used to help draft the project structure, data pipeline,
model and training code, notebooks and the report. The team reviewed, ran, debugged and committed
all code, ran every experiment, and is responsible for the results and analysis.
