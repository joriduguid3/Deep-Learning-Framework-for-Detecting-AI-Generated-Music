"""Small helpers shared by every script: config loading, seeding, device choice."""
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    """Load a YAML config and turn every entry under `paths` into an absolute Path."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg.get("paths", {}).items()}
    return cfg


def set_seed(seed):
    """Seed python, numpy and (if installed) torch so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    """Pick the fastest available torch device: CUDA, then Apple MPS, then CPU."""
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
