# Detecting AI-Generated Music

**ENSF 519 Final Project · Group 13** · Jori Duguid, Sebastian Nieto, Jacob Lever

Streaming platforms are being flooded with tracks from text-to-music generators such as Suno and
Udio. This project trains a binary classifier that takes a **10-second music clip** and outputs the
**probability that it is AI-generated** (1 = AI, 0 = human). We compare three models:

| | Model | Input | Trained from |
|---|---|---|---|
| Baseline | MFCC statistics + logistic regression | 40 MFCC mean/std features | scratch |
| Model 1 | Small ResNet-style CNN + SpecAugment | 128 × 469 log-mel spectrogram | scratch |
| Model 2 | Frozen MERT-95M + layer-weighted linear head | 24 kHz waveform | pretrained backbone |

> **Status:** data pipeline, baseline, CNN and MERT training done, and held-out test-set evaluation complete.
---

## Quick start

```bash
git clone <repo-url> && cd <repo-folder>
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data.download      # ~21 GB, roughly 1 h depending on connection
python -m src.data.prepare       # 5–15 min: builds 2,500 clips + data/manifest.csv
python -m src.features.extract   # caches spectrograms and MFCCs
pytest                           # sanity check

jupyter lab                      # then run notebooks/01 → 05 in order
```

Every script reads its settings from `configs/`, so no paths are hard-coded and the commands work
from the project root on macOS, Linux and Windows.

---

## Requirements

- Python 3.10 or newer (tested on Python 3.14 on macOS with Apple M4 Pro, and Python 3.11.9 on Windows with NVIDIA RTX 4070)
- About 50 GB of free disk space recommended for downloaded archives, extracted audio, clips and features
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
same prompt by different models always land in the same split, so there is no leakage. The data
exploration notebook re-checks this.

The data is not stored in git because it is too large. The scripts above recreate it exactly,
because every random choice uses `seed: 519` from `configs/data.yaml`.

---

## Reproducing the results

| Step | Run | Produces |
|---|---|---|
| 1. Data | `python -m src.data.download`, `prepare`, `extract` | `data/clips/`, `data/manifest.csv`, `data/features/` |
| 2. Explore | `notebooks/01_explore_data.ipynb` | `outputs/figures/` (class balance, spectrograms, average spectrum) |
| 3. Baseline | `notebooks/02_train_baseline.ipynb` | `outputs/baseline/` |
| 4. Model 1 | `notebooks/03_train_cnn.ipynb` (5–15 min on M4 Pro) | `outputs/cnn/` |
| 5. Model 2 | `notebooks/04_train_mert.ipynb` (first run downloads MERT, ~380 MB) | `outputs/mert/` |
| 6. Evaluate | `notebooks/05_evaluate.ipynb` | main results table, ROC curves, confusion matrices |

Run each notebook with **Kernel → Restart Kernel and Run All**. Each training notebook saves the
following in `outputs/<model>/`:

- `model.pt` / `model.joblib`: the trained checkpoint (included in this repo, all under 5 MB)
- `results.json`: parameter count, training time and validation metrics
- `history.json` and `curves.png`: per-epoch loss and validation ROC-AUC

Hyperparameters for all models are in `configs/train.yaml`. Models are selected on validation
ROC-AUC with early stopping, and the test set is only used once, in notebook 05.
To reproduce the test results using the included trained checkpoints, complete the data download, preparation and feature extraction steps, then run `notebooks/05_evaluate.ipynb` directly without retraining the models.

Notebook 05 must use the same `data/manifest.csv` the models were trained on (374 test clips); it checks this and stops otherwise.

---

## Results

Held-out test set of 374 clips (188 human and 186 AI), evaluated using a fixed classification threshold of 0.5. ROC-AUC includes a 95% bootstrap confidence interval.

| Model | Params | Train time | Accuracy | Precision | Recall | F1 | ROC-AUC (95% CI) |
|---|---|---|---|---|---|---|---|
| MFCC + LogReg | 41 | 0.03 s | 0.9626 | 0.9574 | 0.9677 | 0.9626 | 0.9964 (0.9929–0.9989) |
| ResNet CNN | 307,665 | 101.45 s | 0.9652 | 1.0000 | 0.9301 | 0.9638 | 0.9991 (0.9980–0.9999) |
| MERT + head | 2,318 (+94.4M frozen) | 3.44 s | 0.9813 | 0.9735 | 0.9892 | 0.9813 | 0.9995 (0.9986–1.0000) |

MERT achieved the highest test accuracy (98.13%), missing only 2 of 186 AI clips and flagging 5 of 188 human clips. The CNN produced no false positives but missed 13 AI clips. Although both deep learning models outperformed the MFCC baseline, their ROC-AUC confidence intervals overlap, so the differences should be interpreted cautiously. MusicGen-medium was the hardest generator for all three models: the CNN caught 81.4% of its clips, the baseline 90.7% and MERT 97.7%. AudioLDM2 and MusicLDM clips were all detected by every model.

MERT's training time refers to training the classification head and excludes frozen backbone feature extraction.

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
  models/mert_head.py     Model 2: MERT embedding extraction and linear head
notebooks/                01 explore · 02 baseline · 03 CNN · 04 MERT · 05 evaluate
tests/                    unit tests for the split, features, models and metrics (including test_metrics.py)
outputs/                  checkpoints, metrics and figures (tracked in git)
  eval/                   held-out test results and evaluation figures from notebook 05
data/                     raw audio, clips and features (not in git; made by the scripts)
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root, or start Jupyter there. |
| pytest says "import file mismatch" | A copy of the project is inside the repo folder. Move it out and delete `__pycache__` folders. |
| MERT fails to load in notebook 04 | MERT uses custom model code; try `pip install "transformers<4.50"`. |
| A few "skip …" lines during `prepare` | Expected: FMA small contains some corrupt MP3s, which are skipped. |
| Download stops partway | Re-run the same command. Finished files are skipped, and partial ones restart. |
| MERT returns no hidden states in notebook 04 | Newer transformers ignore `output_hidden_states` in MERT's custom code. `embed_clips` collects the 13 layers with forward hooks instead, so no downgrade is needed. |

---

## Team contributions

| Member | Work |
|---|---|
| Jacob Lever | ResNet CNN and MERT model training (notebooks 03 and 04), layer-weighted classification head, tests and README documentation |
| Jori Duguid | Project setup, data pipeline (download, preprocessing, leak-free split, feature caching), tests, metrics and plotting helpers, data exploration, MFCC baseline, ResNet CNN architecture and training loop |
| Sebastian Nieto | Test-set evaluation, evaluation metrics and tests, results analysis, figures and README documentation |
---

## Acknowledgements and references

**Datasets**
- M. Defferrard et al., "FMA: A Dataset for Music Analysis," ISMIR 2017. https://github.com/mdeff/fma
- L. Comanducci et al., "FakeMusicCaps: A Dataset for Detection and Attribution of Synthetic Music
  Generated via Text-to-Music Models," *J. Imaging*, 2025. https://doi.org/10.3390/jimaging11070242

**Pretrained model**
- Y. Li et al., "MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised
  Training," ICLR 2024. Weights: https://huggingface.co/m-a-p/MERT-v1-95M

**Methods**
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016 (residual blocks).
- D. Park et al., "SpecAugment," Interspeech 2019 (frequency and time masking).

**Libraries:** PyTorch, Hugging Face Transformers, librosa, pyloudnorm, scikit-learn, NumPy,
pandas, matplotlib, Jupyter.

**AI tool use:** Claude (Anthropic) was used to help draft the project structure, data pipeline,
model and to help with writing training code and notebooks. The team reviewed, ran, debugged and committed
all code, and is responsible for the experiments, results and analysis.
