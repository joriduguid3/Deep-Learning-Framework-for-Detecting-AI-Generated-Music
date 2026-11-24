"""Classification metrics used for every model, so comparisons are fair."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def compute_metrics(y_true, y_prob, threshold=0.5):
    """Accuracy, precision, recall, F1 (for the AI class) and ROC-AUC.

    y_true: 0/1 labels (1 = AI). y_prob: predicted probability of AI.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan"),
    }


def bootstrap_auc_ci(y_true, y_prob, n_boot=1000, seed=0, alpha=0.05):
    """95% confidence interval for ROC-AUC by resampling the test clips with replacement.

    The test set is small (~375 clips), so this shows how much of a gap between
    two models could just be noise. Returns (low, high).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:  # need both classes for AUC
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return float(np.quantile(aucs, alpha / 2)), float(np.quantile(aucs, 1 - alpha / 2))


def accuracy_by_group(y_true, y_prob, groups, threshold=0.5):
    """Accuracy and clip count for each value in `groups` (e.g. the generator name).

    For a group that only has AI clips this is the same as recall on that group.
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    groups = np.asarray(groups)
    out = {}
    for g in sorted(np.unique(groups)):
        mask = groups == g
        out[g] = {"accuracy": float((y_pred[mask] == y_true[mask]).mean()), "n": int(mask.sum())}
    return out
