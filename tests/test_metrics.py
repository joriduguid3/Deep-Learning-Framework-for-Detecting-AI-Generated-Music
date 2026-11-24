import numpy as np

from src.metrics import accuracy_by_group, bootstrap_auc_ci, compute_metrics


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0


def test_bootstrap_ci_contains_auc():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.25, 300), 0, 1)
    auc = compute_metrics(y, p)["roc_auc"]
    low, high = bootstrap_auc_ci(y, p, n_boot=200)
    assert low <= auc <= high
    assert high - low < 0.2


def test_accuracy_by_group():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0.1, 0.9, 0.8, 0.2, 0.7])
    res = accuracy_by_group(y, p, ["human", "human", "a", "a", "b"])
    assert res["human"] == {"accuracy": 0.5, "n": 2}
    assert res["a"]["accuracy"] == 0.5
    assert res["b"]["accuracy"] == 1.0
